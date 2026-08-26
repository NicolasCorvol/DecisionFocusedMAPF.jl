using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using DecisionFocusedMAPF          # __init__ : enregistre les cartes importées
using MultiAgentPathFinding
using MultiAgentPathFinding: dijkstra, replace_weights, reconstruct_path
using MultiAgentPathFinding:
    Reservation,
    update_reservation!,
    DijkstraStorage,
    dijkstra!,
    TemporalAstarStorage,
    reset!,
    neighbors_and_weights,
    is_occupied_vertex,
    is_occupied_edge,
    is_safe_vertex_to_stop,
    NoConflictFreePathError
using Graphs: nv
using SimpleWeightedGraphs: get_weight, weighttype
using SparseArrays: rowvals, nzrange
using Statistics: mean, std
using Flux
using Flux: @layer
using InferOpt
using Random
using ProgressMeter: @showprogress
using Plots

# Features par arête (FEATURE_NAMES, edge_list, agent_features), features
# avancées par agent (ADVANCED_FEATURE_NAMES) et topologiques par graphe
# (GRAPH_FEATURE_NAMES) : on réutilise src/Features.jl tel quel plutôt que d'en
# dupliquer une variante ici.
include(joinpath(@__DIR__, "..", "src", "Features.jl"))

# =============================================================================
# EXTENSION TEMPORELLE — (agent, arête, temps)
# =============================================================================
#
# DAG temps-étendu : sommets (u, t) pour t = 1..T+1, transitions t = 1..T.
#
#   move  (u,t) -> (v,t+1)   coût = -θ_a(u,v)                constant en t
#   wait  (u,t) -> (u,t+1)   coût = -(θ_a(u,u) + η_a(u,t))   dépend de t
#
# θ et y vivent dans R^(T·|E|), l'indicateur des arcs du DAG, rangé en deux
# blocs contigus (Emove = |E| - |V| = nb d'arêtes de mouvement) :
#
#   [(t-1)·Emove + k]         arête de mouvement k à la transition t
#   [T·Emove + (t-1)·V + u]   attente en u à la transition t
#
# Une transition allume exactement UNE coordonnée. y est donc un indicateur 0/1
# en bijection avec le chemin : l'ordre des mouvements est encodé, aucun
# décodeur n'est nécessaire.
#
# Assemblage de θ à partir des deux têtes du modèle :
#
#   θ = vcat( repeat(θ_move, T) ,  repeat(θ_wait, T) .+ vec(η) )
#
# θ_move ∈ R^Emove et θ_wait ∈ R^V viennent de la tête « arête » (constants en
# temps), η ∈ R^(V×T) de la tête « attente ». L'objectif reste exactement
# dot(θ, y) : LinearMaximizer vanilla, pas de g custom. Chaque paramètre de base
# reçoit T coordonnées, donc T bruits indépendants sous PerturbedAdditive —
# c'est ce qui permet à la loss de distinguer « arête e au temps 3 » de
# « arête e au temps 5 ».
#
# Signe : InferOpt MAXIMISE θᵀy et on minimise un coût, donc coût = -θ. La tête
# arête sort -softplus (θ ≤ 0, coût ≥ 0) ; la tête η est LIBRE, car il faut que
# le coût d'attente puisse devenir NÉGATIF : sinon retirer une attente d'un
# chemin donne un chemin valide de coût strictement inférieur, et le plus court
# chemin du DAG n'attend jamais. Le DP par couches accepte les poids négatifs,
# contrairement à Dijkstra — d'où l'absence de COST_FLOOR, qui cassait par
# ailleurs la linéarité de θᵀy que suppose la loss de Fenchel-Young.

# Grille d'entraînement : on croise les type_ids avec plusieurs tailles
# d'instance. Le code est indépendant de la taille — T, le layout et |θ| sont
# recalculés par instance, et z a une longueur fixe — donc on peut mélanger
# librement les densités, et même les cartes.
#
# Tout est pilotable par variables d'environnement, pour enchaîner les
# variantes sans éditer le fichier :
#
#   INSTANCE=maze-32-32-4 AGENTS=20,25,30 N_TRAIN=8 N_VAL=2 N_TEST=3 \
#     NB_EPOCHS=30 julia --project=. script/temporal_test.jl
#
# ATTENTION mémoire : x_wait fait V·T·10 flottants par agent, soit 0.03 Mio sur
# empty-8-8 mais 4 Mio sur maze-32-32-4 (V=790, T=132). Sur les grandes cartes
# il faut réduire N_TRAIN et le nombre de densités.
# --- tailles d'instance -------------------------------------------------------
#
# Nombres d'agents : liste, intervalle, ou mélange des deux séparé par des
# virgules. Toutes ces formes sont acceptées :
#
#   20,25,30      liste explicite
#   20-30         intervalle, pas de 1
#   20-30:2       intervalle, pas de 2
#   20:30         idem (notation Julia)
#   10:2:30       idem
#   20-24,30      mélange
function parse_counts(spec::AbstractString)
    out = Int[]
    for piece in split(spec, ',')
        piece = strip(piece)
        isempty(piece) && continue
        if occursin('-', piece)
            body, step = occursin(':', piece) ? split(piece, ':'; limit=2) : (piece, "1")
            bounds = parse.(Int, split(body, '-'))
            length(bounds) == 2 || error("intervalle mal formé : \"$piece\"")
            append!(out, bounds[1]:parse(Int, step):bounds[2])
        elseif occursin(':', piece)
            parts = parse.(Int, split(piece, ':'))
            append!(out, length(parts) == 2 ? (parts[1]:parts[2]) : (parts[1]:parts[2]:parts[3]))
        else
            push!(out, parse(Int, piece))
        end
    end
    isempty(out) && error("spécification d'agents vide : \"$spec\"")
    return sort(unique(out))
end

# --- cartes ------------------------------------------------------------------
#
# Une « spécification de cartes » associe à chaque carte les tailles d'instance
# à en tirer, parce que les bandes de faisabilité diffèrent beaucoup d'une carte
# à l'autre (≤22 agents sur empty-8-8, ≤60 sur empty-16-16, ≤30 sur maze-32-32-4).
#
#   maze-32-32-4                              une carte, tailles de AGENTS
#   room-32-32-4,random-32-32-10              deux cartes, tailles de AGENTS
#   empty-16-16@40-60:10+room-32-32-4@20-30:5 tailles propres à chaque carte
#
# Le séparateur de cartes est `+` dès qu'on utilise `@` ; la virgule reste
# acceptée dans le cas simple, où elle ne peut pas être confondue avec la
# virgule d'une liste de tailles.
const MapSpec = Pair{String,Vector{Int}}

function parse_maps(spec::AbstractString, default_counts)
    entries = if occursin('+', spec)
        split(spec, '+')
    elseif occursin('@', spec)
        [spec]
    else
        split(spec, ',')
    end
    out = MapSpec[]
    for entry in entries
        entry = strip(entry)
        isempty(entry) && continue
        if occursin('@', entry)
            name, counts = split(entry, '@'; limit=2)
            push!(out, String(strip(name)) => parse_counts(counts))
        else
            push!(out, String(entry) => collect(default_counts))
        end
    end
    isempty(out) && error("spécification de cartes vide : \"$spec\"")
    return out
end

const AGENT_COUNTS = parse_counts(get(ENV, "AGENTS", "20:30"))
const N_TRAIN = parse(Int, get(ENV, "N_TRAIN", "18"))
const N_VAL = parse(Int, get(ENV, "N_VAL", "3"))
const N_TEST = parse(Int, get(ENV, "N_TEST", "4"))
const TRAIN_MAPS = parse_maps(get(ENV, "INSTANCE", "empty-8-8"), AGENT_COUNTS)
const TEST_MAPS = if haskey(ENV, "TEST_INSTANCE")
    parse_maps(ENV["TEST_INSTANCE"], AGENT_COUNTS)
else
    TRAIN_MAPS
end
# Test sur d'autres cartes que l'entraînement : c'est l'expérience de
# généralisation. Aucune fuite n'est alors possible, donc on prend les premiers
# type_ids de la carte de test au lieu de continuer la numérotation.
const CROSS_MAP = TEST_MAPS != TRAIN_MAPS

maps_label(maps) = join(first.(maps), "+")
const INSTANCE = maps_label(TRAIN_MAPS)

const TRAIN_IDS = 1:N_TRAIN
const VAL_IDS = (N_TRAIN + 1):(N_TRAIN + N_VAL)
const TEST_IDS = CROSS_MAP ? (1:N_TEST) : ((N_TRAIN + N_VAL + 1):(N_TRAIN + N_VAL + N_TEST))
const HORIZON_FACTOR = 1.5      # makespan/max_dist mesuré : moyenne 1.07, max 1.38
const HORIZON_SLACK = 1
const EDGE_SHIFT = 0.0          # ablation : décalage constant ajouté à tous les arcs

const NB_EPOCHS = parse(Int, get(ENV, "NB_EPOCHS", "30"))
const EPS = parse(Float64, get(ENV, "EPS", "0.05"))
const NB_SAMPLES = parse(Int, get(ENV, "NB_SAMPLES", "10"))
const LR = parse(Float64, get(ENV, "LR", "1e-3"))
const COST_FLOOR = 1e-3         # inférence uniquement : A* exige des coûts > 0

# =============================================================================
# Layout du DAG temporel
# =============================================================================

#   move_edges[k] = (u,v) avec u < v, dans l'ordre de edge_list
#   move_row[k]   = position de cette arête dans edge_list complet
#   loop_row[u]   = position de la boucle (u,u) dans edge_list complet
#   adj[u]        = [(v, k)] avec k l'indice dans move_edges
function temporal_layout(graph, T::Int)
    edges = edge_list(graph)
    V = nv(graph)
    move_edges, move_row = Tuple{Int,Int}[], Int[]
    loop_row = zeros(Int, V)
    for (r, (u, v)) in enumerate(edges)
        if u == v
            loop_row[u] = r
        else
            push!(move_edges, (u, v))
            push!(move_row, r)
        end
    end
    @assert all(>(0), loop_row) "chaque sommet doit porter une boucle d'attente"
    move_index = Dict(e => k for (k, e) in enumerate(move_edges))
    adj = [Tuple{Int,Int}[] for _ in 1:V]
    for (k, (u, v)) in enumerate(move_edges)
        push!(adj[u], (v, k))
        push!(adj[v], (u, k))
    end
    Emove = length(move_edges)
    return (;
        edges, move_edges, move_index, move_row, loop_row, adj,
        V, E=length(edges), Emove, T, n=T * (Emove + V),
    )
end

move_pos(layout, k::Int, t::Int) = (t - 1) * layout.Emove + k
wait_pos(layout, u::Int, t::Int) = layout.T * layout.Emove + (t - 1) * layout.V + u
move_block(y, inst) = @view y[1:(inst.layout.T * inst.layout.Emove)]
wait_block(y, inst) = @view y[(inst.layout.T * inst.layout.Emove + 1):end]

# T = facteur × plus long trajet optimal de l'instance (cf. notes de réunion).
function horizon(mapf, from_deps; factor=HORIZON_FACTOR, slack=HORIZON_SLACK)
    d = maximum(from_deps[a][mapf.arrivals[a]] for a in eachindex(mapf.arrivals))
    return ceil(Int, factor * d) + slack
end

# Chemin (un sommet par pas de temps) -> indicateur des arcs du DAG.
function encode_temporal_path(path, layout)
    (; move_index, n, T) = layout
    @assert length(path) - 1 <= T "chemin de longueur $(length(path)-1) > horizon T=$T"
    y = zeros(Float32, n)
    for t in 1:(length(path) - 1)
        u, v = path[t], path[t + 1]
        if u == v
            y[wait_pos(layout, u, t)] = 1
        else
            y[move_pos(layout, move_index[minmax(u, v)], t)] = 1
        end
    end
    return y
end

# =============================================================================
# Features
# =============================================================================
#
# x_edge : une ligne par ARÊTE (boucles comprises), 6 colonnes — `agent_features`
#          de src/Features.jl. La tête θ sort |E| valeurs, éclatées ensuite en
#          θ_move (move_row) et θ_wait (loop_row).
# z      : un vecteur par AGENT, 38 valeurs — features avancées (distances aux
#          autres agents, largeurs de MDD, conflits de MDD) et topologiques du
#          graphe. Diffusées sur toutes les lignes par les deux têtes.
# x_wait : une ligne par (SOMMET, TEMPS), V·T lignes, 10 colonnes. Lignes
#          ordonnées `for t in 1:T, u in 1:V` — u varie le plus vite, comme
#          l'offset (t-1)·V + u du bloc wait.

const WAIT_FEATURE_NAMES = [
    "margin",     # (t-1) - d(dep,u) : retard accumulé si on est en u au temps t
    "reachable",  # 1 ssi d(dep,u) <= t-1
    "dist_dep",
    "dist_arr",
    "detour_u",   # 0 ssi u est sur un plus court chemin de l'agent
    "t_rel",      # (t-1) / trip
    "is_dep",
    "is_arr",
    "occ_self",   # occupation espérée de u au temps t+1 par les AUTRES agents
    "occ_ahead",  # max de occ_self sur les voisins : "la case d'après est prise"
]

# occ[b][u, τ] = probabilité que l'agent b soit en u au TEMPS τ (τ = 1..T+1)
# sous tirage uniforme d'un de ses plus courts chemins ; 1 sur son arrivée une
# fois garé. On garde la décomposition par agent pour pouvoir retirer sa propre
# contribution quand on construit les features de l'agent a.
#
# C'est la seule information « les autres agents » du modèle, et c'est elle qui
# porte la cause de l'attente : on n'attend que parce qu'une case visée est
# occupée. Sans elle, rien ne distingue un (u,t) où il faut attendre d'un (u,t)
# qui lui ressemble.
function expected_occupancy(mapf, from_deps, to_arrs, T)
    V = nv(mapf.graph)
    A = length(mapf.departures)
    occ = [zeros(Float32, V, T + 1) for _ in 1:A]
    for b in 1:A
        arr = mapf.arrivals[b]
        levels = build_mdd(from_deps[b], to_arrs[b], Int(from_deps[b][arr]))
        for τ in 1:(T + 1)
            if τ <= length(levels)
                level = levels[τ]
                isempty(level) && continue
                p = 1.0f0 / length(level)
                for v in level
                    occ[b][v, τ] += p
                end
            else
                occ[b][arr, τ] += 1
            end
        end
    end
    return occ
end

function wait_features(layout, dep, arr, from_dep, to_arr, occ_others)
    (; adj, V, T) = layout
    trip = from_dep[arr]
    scale = maximum(filter(isfinite, to_arr))
    tscale = max(trip, 1)
    x = zeros(Float32, V * T, length(WAIT_FEATURE_NAMES))
    r = 0
    for t in 1:T, u in 1:V
        r += 1
        dd, da = from_dep[u], to_arr[u]
        x[r, 1] = (t - 1 - dd) / scale
        x[r, 2] = dd <= t - 1
        x[r, 3] = dd / scale
        x[r, 4] = da / scale
        x[r, 5] = (dd + da - trip) / scale
        x[r, 6] = (t - 1) / tscale
        x[r, 7] = u == dep
        x[r, 8] = u == arr
        x[r, 9] = occ_others[u, t + 1]
        ahead = 0.0f0
        for (v, _) in adj[u]
            ahead = max(ahead, occ_others[v, t + 1])
        end
        x[r, 10] = ahead
    end
    return x
end

# =============================================================================
# Dataset
# =============================================================================

# Le découpage se fait par type_id, jamais par instance : les instances d'un
# même type_id partagent leurs agents, un split aléatoire fuiterait.
function make_scens(ids, maps=TRAIN_MAPS; scen_type="even")
    out = BenchmarkScenario[]
    for (name, counts) in maps, id in ids, a in counts
        push!(out, BenchmarkScenario(; instance=name, scen_type, type_id=id, agents=a))
    end
    return out
end

# Contexte complet d'une instance : un seul MAPF, un seul Dijkstra par agent,
# un seul T et un seul layout partagés par les features, les cibles et les
# instances du maximiseur.
function build_context(scen::BenchmarkScenario)
    mapf = MAPF(scen)
    A = length(mapf.departures)
    edges = edge_list(mapf.graph)

    # `agent_features` de Features.jl rend aussi les deux vecteurs de distances,
    # qu'on réutilise pour l'horizon, les features (u,t) et les features avancées.
    x_edges = Vector{Matrix{Float32}}(undef, A)
    from_deps = Vector{Vector{Float64}}(undef, A)
    to_arrs = Vector{Vector{Float64}}(undef, A)
    for a in 1:A
        x, fd, ta = agent_features(mapf.graph, edges, mapf.departures[a], mapf.arrivals[a])
        x_edges[a], from_deps[a], to_arrs[a] = x, fd, ta
    end

    Th = horizon(mapf, from_deps)
    lay = temporal_layout(mapf.graph, Th)
    occ = expected_occupancy(mapf, from_deps, to_arrs, Th)
    occ_all = sum(occ)
    adv = advanced_features_all_agents(mapf, from_deps, to_arrs)
    top = topological_features_all_agents(mapf.graph)

    xs = map(1:A) do a
        dep, arr = mapf.departures[a], mapf.arrivals[a]
        return (;
            x_edge=x_edges[a],
            x_wait=wait_features(lay, dep, arr, from_deps[a], to_arrs[a], occ_all .- occ[a]),
            z=vcat(adv[a], top),
            move_row=lay.move_row,
            loop_row=lay.loop_row,
            T=lay.T,
        )
    end
    instances = [(; layout=lay, dep=mapf.departures[a], arr=mapf.arrivals[a]) for a in 1:A]
    ys = [encode_temporal_path(p, lay) for p in Solution(scen).paths]
    return (; scen, mapf, layout=lay, xs, ys, instances)
end

const Z_FEATURE_NAMES = ADVANCED_FEATURE_NAMES_TOPO

# Normalisation de z : moyenne / écart-type calculés sur le TRAIN uniquement,
# réutilisés tels quels pour val / test / inférence (pas de fuite de données).
#
# Piège : les 15 features topologiques ne dépendent que du graphe, donc elles
# sont IDENTIQUES sur toutes les instances d'une même carte, et leur écart-type
# vaut zéro à l'arrondi Float32 près. Un simple `.+ 1e-6` transformait alors le
# bruit d'arrondi en features énormes — sur `num_edges = 2137`, un ulp de 6e-5
# divisé par 1e-6 donne 60, et le coût appris explosait jusqu'à 1e3. On
# neutralise ces colonnes (écart-type ramené à 1, donc valeur normalisée ≈ 0)
# au lieu de les amplifier. Le seuil est RELATIF à la moyenne, parce que les
# features vont de 0 à quelques milliers.
function z_normalization(data)
    Z = reduce(hcat, getfield.(data.x, :z))
    m = vec(mean(Z; dims=2))
    s = vec(std(Z; dims=2))
    floor_rel = 1.0f-3 .* (abs.(m) .+ 1.0f0)
    s = ifelse.(s .< floor_rel, one(eltype(s)), s)
    return m, s
end

# Certaines solutions du tracker ont un chemin de moins que le nombre d'agents :
# un agent dont le départ est déjà l'arrivée a un plan vide, et la ligne vide
# finale est perdue à l'import. `read_benchmark_solution` désaligne alors tous
# les agents suivants et lève. On écarte ces instances — 2 sur 20 sur
# maze-32-32-4 — plutôt que de corriger le parseur du package.
function build_contexts(scens)
    ctxs = []
    skipped = 0
    for scen in scens
        try
            push!(ctxs, build_context(scen))
        catch
            skipped += 1
        end
    end
    skipped > 0 && @warn "$skipped instance(s) écartée(s) : solution du tracker illisible"
    return identity.(ctxs)
end

# Un échantillon = un agent. L'ensemble réalisable étant un produit, les
# gradients sont identiques au cas « un échantillon = une instance ».
function flatten(contexts)
    return (;
        x=reduce(vcat, (ctx.xs for ctx in contexts)),
        y=reduce(vcat, (ctx.ys for ctx in contexts)),
        instances=reduce(vcat, (ctx.instances for ctx in contexts)),
    )
end

# =============================================================================
# Le maximiseur : plus court chemin dans le DAG temporel (DP par couches)
# =============================================================================
#
# Complexité O(T·(V + Emove)). Le DAG accepte les poids négatifs.
#
# Sommet d'arrivée : les arcs WAIT y sont interdits. Sans ça, un coût d'attente
# négatif ferait flâner l'agent sur son but jusqu'à T. Les arcs de MOUVEMENT
# sortant de arr restent ouverts, donc un chemin qui repasse par son arrivée
# reste représentable (mesuré : 0.6 % des cibles à 20 agents ; attente sur son
# propre but : 0 sur le train).

function temporal_dp_path(θ, instance)
    (; layout, dep, arr) = instance
    (; adj, V, T, Emove) = layout
    W = float(eltype(θ))
    shift = W(EDGE_SHIFT)

    D = fill(W(Inf), V, T + 1)
    prev = zeros(Int32, V, T + 1)
    D[dep, 1] = zero(W)
    woff = T * Emove

    @inbounds for t in 1:T
        moff = (t - 1) * Emove
        voff = woff + (t - 1) * V
        for u in 1:V
            du = D[u, t]
            isinf(du) && continue
            if u != arr
                c = du - θ[voff + u] + shift
                if c < D[u, t + 1]
                    D[u, t + 1] = c
                    prev[u, t + 1] = u
                end
            end
            for (v, k) in adj[u]
                c = du - θ[moff + k] + shift
                if c < D[v, t + 1]
                    D[v, t + 1] = c
                    prev[v, t + 1] = u
                end
            end
        end
    end

    tstar, best = 0, W(Inf)
    @inbounds for t in 1:(T + 1)
        if D[arr, t] < best
            best, tstar = D[arr, t], t
        end
    end
    tstar == 0 && error("aucun chemin de $dep vers $arr dans l'horizon T=$T")

    path = Vector{Int}(undef, tstar)
    path[tstar] = arr
    for t in tstar:-1:2
        path[t - 1] = prev[path[t], t]
    end
    @assert path[1] == dep
    return path
end

# La couche CO vue par InferOpt : θ -> y.
function temporal_shortest_path(θ; instance)
    return encode_temporal_path(temporal_dp_path(θ, instance), instance.layout)
end

# =============================================================================
# Modèle statistique et loss
# =============================================================================

# Deux têtes, chacune bâtie sur le même patron que DFLModel : une branche qui
# voit une ligne à la fois (arête, ou couple (sommet, temps)), une branche qui
# voit le vecteur z de l'agent, diffusé sur toutes les lignes, puis une fusion.
# Les deux têtes ne partagent aucun paramètre.
@kwdef struct StatisticalModel{E,A1,C1,W,A2,C2}
    "θ : une arête à la fois"
    edge_net::E
    "θ : features avancées de l'agent"
    agent_net_θ::A1
    "θ : fusion -> un coût par arête"
    combine_θ::C1
    "η : un couple (sommet, temps) à la fois"
    wait_net::W
    "η : features avancées de l'agent"
    agent_net_η::A2
    "η : fusion -> une correction par (u,t)"
    combine_η::C2
    z_mean::Vector{Float32}
    z_std::Vector{Float32}
end

@layer StatisticalModel trainable = (
    edge_net, agent_net_θ, combine_θ, wait_net, agent_net_η, combine_η
)

# Sorties intermédiaires des deux têtes. Le forward et les diagnostics passent
# tous les deux par ici, pour qu'il n'existe qu'une seule définition de θ et η.
function heads(m::StatisticalModel, x)
    (; x_edge, x_wait, z) = x
    zn = (z .- m.z_mean) ./ m.z_std
    hx = m.edge_net(permutedims(x_edge))
    θ = -softplus.(vec(m.combine_θ(vcat(hx, repeat(m.agent_net_θ(zn), 1, size(hx, 2))))))
    hw = m.wait_net(permutedims(x_wait))
    η = vec(m.combine_η(vcat(hw, repeat(m.agent_net_η(zn), 1, size(hw, 2)))))
    return (; θ, η)
end

function (m::StatisticalModel)(x)
    (; θ, η) = heads(m, x)
    return vcat(repeat(θ[x.move_row], x.T), repeat(θ[x.loop_row], x.T) .+ η)
end

# η est initialisé à 0 (dernière couche de combine_η à zéro) : le modèle démarre
# exactement sur le régime statique, où le DP n'attend jamais.
function generate_statistical_model(
    z_mean, z_std;
    hidden_edge::Int=16, hidden_wait::Int=16, hidden_agent::Int=8, hidden_combine::Int=16,
)
    return StatisticalModel(;
        edge_net=Dense(length(FEATURE_NAMES) => hidden_edge, relu),
        agent_net_θ=Dense(length(Z_FEATURE_NAMES) => hidden_agent, leakyrelu),
        combine_θ=Chain(
            Dense(hidden_edge + hidden_agent => hidden_combine, relu),
            Dense(hidden_combine => 1),
        ),
        wait_net=Dense(length(WAIT_FEATURE_NAMES) => hidden_wait, relu),
        agent_net_η=Dense(length(Z_FEATURE_NAMES) => hidden_agent, leakyrelu),
        combine_η=Chain(
            Dense(hidden_wait + hidden_agent => hidden_combine, relu),
            Dense(hidden_combine => 1; init=Flux.zeros32),
        ),
        z_mean=Float32.(z_mean),
        z_std=Float32.(z_std),
    )
end

function make_loss(; ε::Float64=EPS, nb_samples::Int=NB_SAMPLES, seed=nothing)
    maximizer = LinearMaximizer(temporal_shortest_path)
    perturbed = PerturbedAdditive(maximizer; ε, nb_samples, threaded=true, seed)
    return FenchelYoungLoss(perturbed), perturbed
end

function mean_loss(loss, model, data)
    return mean(
        loss(model(x), y; instance=inst) for
        (x, y, inst) in zip(data.x, data.y, data.instances)
    )
end

# =============================================================================
# Entraînement
# =============================================================================

function train_model(
    initial_model, train, val;
    nb_epochs::Int=NB_EPOCHS, ε::Float64=EPS, nb_samples::Int=NB_SAMPLES,
    seed::Int=0, lr::Float64=LR, verbose::Bool=true, freeze_eta::Bool=false,
    callback=nothing,
)
    rng_state = copy(Random.default_rng())
    Random.seed!(seed)
    loss, _ = make_loss(; ε, nb_samples)
    model = deepcopy(initial_model)
    opt_state = Flux.setup(Flux.Adam(lr), model)
    # Ablation « modèle statique » : η reste à sa valeur d'initialisation, 0.
    # Le DP ne peut alors jamais attendre — c'est exactement l'expressivité de
    # la formulation sans graphe temporel, mais à features, architecture, loss
    # et maximiseur strictement identiques.
    if freeze_eta
        Flux.Optimisers.freeze!(opt_state.wait_net)
        Flux.Optimisers.freeze!(opt_state.agent_net_η)
        Flux.Optimisers.freeze!(opt_state.combine_η)
    end

    train_losses = [mean_loss(loss, model, train)]
    val_losses = [mean_loss(loss, model, val)]
    best_model, best_val = deepcopy(model), val_losses[1]

    @showprogress for epoch in 1:nb_epochs
        epoch_loss = 0.0
        for (x, y, inst) in zip(train.x, train.y, train.instances)
            l, grads = Flux.withgradient(m -> loss(m(x), y; instance=inst), model)
            epoch_loss += l
            Flux.update!(opt_state, model, grads[1])
        end
        push!(train_losses, epoch_loss / length(train.x))
        push!(val_losses, mean_loss(loss, model, val))
        if val_losses[end] < best_val
            best_val, best_model = val_losses[end], deepcopy(model)
        end
        if verbose && epoch % 20 == 0
            println(
                "  epoch $(lpad(epoch, 3)) : train=$(round(train_losses[end]; digits=4)) ",
                "val=$(round(val_losses[end]; digits=4))",
            )
        end
        # Hook par epoch : `experiment.jl` s'en sert pour mesurer le gap de test
        # en cours d'entraînement et alimenter metrics.csv.
        isnothing(callback) ||
            callback(epoch, train_losses[end], val_losses[end], model)
    end
    copy!(Random.default_rng(), rng_state)
    return (; model, best_model, train_losses, val_losses, loss)
end

# =============================================================================
# Inférence : prioritized planning sur le graphe temporel
# =============================================================================
#
# `temporal_astar!` du package lit les poids dans le graphe, donc constants en
# temps : on en reprend la boucle avec UNE ligne changée, le coût de la boucle
# (v == u) est lu dans `c_wait[u, t]`.
#
# Deux différences assumées avec le DP d'entraînement :
#   - les coûts d'attente sont translatés pour redevenir > 0, car A* l'exige.
#     Une translation ADDITIVE préserve exactement les écarts entre (u,t), donc
#     le « où/quand attendre » appris survit ; seul l'arbitrage global
#     attendre/avancer est décalé.
#   - attendre sur son arrivée est ici AUTORISÉ : il n'y a plus de perturbation,
#     donc plus de risque de flânage, et l'interdire casserait la faisabilité
#     quand `is_safe_vertex_to_stop` est faux.

# θ (sortie du modèle) -> coûts positifs utilisables par A*.
#   - `full` : un coût par arête, dans l'ordre de edge_list (pour replace_weights)
#   - `c_wait` : matrice V×T des coûts d'attente
function inference_costs(θ, layout)
    (; move_row, loop_row, V, T, E, Emove) = layout
    c_move = max.(Float64.(-θ[1:Emove]), COST_FLOOR)
    woff = T * Emove
    c_wait = Matrix{Float64}(undef, V, T)
    for t in 1:T, u in 1:V
        c_wait[u, t] = -Float64(θ[woff + (t - 1) * V + u])
    end
    c_wait .+= max(0.0, COST_FLOOR - minimum(c_wait))
    full = Vector{Float64}(undef, E)
    full[move_row] .= c_move
    # Les boucles de `full` ne servent qu'à l'heuristique, qui ne les emprunte
    # jamais ; on y met une borne inférieure des coûts d'attente pour rester
    # admissible en toutes circonstances.
    full[loop_row] .= vec(minimum(c_wait; dims=2))
    return full, c_wait
end

function temporal_astar_wait!(
    storage, g, c_wait, dep::Integer, arr::Integer;
    heuristic::Vector, reservation::Reservation,
    conflict_price::Union{Nothing,Real}=nothing,
)
    reset!(storage)
    (; heap, parents, dists) = storage
    W = weighttype(g)
    Tmax = size(c_wait, 2)
    if !is_occupied_vertex(reservation, 1, dep)
        dists[1, dep] = zero(W)
        push!(heap, (1, dep) => (zero(W), heuristic[dep]))
    end
    while !isempty(heap)
        (t, u), (du, _) = pop!(heap)
        if t > reservation.max_time[] + nv(g) + 1
            continue
        elseif u == arr && is_safe_vertex_to_stop(reservation, t, u)
            return reconstruct_path(storage, dep, arr, t)
        elseif du <= dists[t, u]
            dists[t, u] = du
            for (v, w_uv) in neighbors_and_weights(g, u)
                heuristic[v] == typemax(W) && continue
                c = v == u ? W(c_wait[u, min(t, Tmax)]) : w_uv
                if is_occupied_vertex(reservation, t + 1, v) ||
                   is_occupied_edge(reservation, t, u, v)
                    isnothing(conflict_price) && continue
                    c += conflict_price
                end
                dv = get(dists, (t + 1, v), typemax(W))
                if du + c < dv
                    parents[t + 1, v] = (t, u)
                    dists[t + 1, v] = du + c
                    push!(heap, (t + 1, v) => (du + c, du + c + heuristic[v]))
                end
            end
        end
    end
    throw(NoConflictFreePathError(dep, arr))
end

function prioritized_planning(mapf, θs, layout, order; conflict_factor::Float64=1.0)
    (; departures, arrivals) = mapf
    reservation = Reservation()
    paths = Vector{Vector{Int}}(undef, length(departures))
    for a in order
        full, c_wait = inference_costs(θs[a], layout)
        graph_a = replace_weights(mapf.graph, full)
        conflict_price = conflict_factor * nv(graph_a) * max(maximum(full), maximum(c_wait))
        dij = DijkstraStorage(graph_a)
        astar = TemporalAstarStorage(graph_a)
        dijkstra!(dij, graph_a, arrivals[a])
        paths[a] = temporal_astar_wait!(
            astar, graph_a, c_wait, departures[a], arrivals[a];
            reservation, heuristic=dij.dists, conflict_price,
        )
        update_reservation!(reservation, paths[a], a, mapf)
    end
    return Solution(paths)
end

