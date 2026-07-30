using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using MultiAgentPathFinding
using MultiAgentPathFinding: vectorize_weights, replace_weights, dijkstra, reconstruct_path
using MultiAgentPathFinding:
    Reservation,
    update_reservation!,
    DijkstraStorage,
    dijkstra!,
    TemporalAstarStorage,
    temporal_astar!
using Flux
using InferOpt
using Graphs: nv, ne, edges, src, dst
using SimpleWeightedGraphs: get_weight
using SparseArrays: rowvals, nzrange
using Random
using Statistics: mean
using ProgressMeter: @showprogress
using Plots
# `import` et pas `using` : Plots et CairoMakie exportent tous deux plot/savefig.
# Charger CairoMakie suffit à activer le backend dont `plot_mapf` a besoin.
using CairoMakie: CairoMakie

# ÉTAPE 1 — Parsing d'une instance
# `BenchmarkScenario` = (carte, type (even / random), num du scénario, nombre d'agents). 
# => clé pour aller chercher les fichiers (téléchargés par DataDeps dans ~/.julia/scratchspaces/<uuid-DataDeps>/datadeps/).

scen = BenchmarkScenario(;
    instance="empty-8-8",   # carte 8x8 sans obstacle
    scen_type="even",       # agents répartis uniformément par distance
    type_id=1,              # 1/25
    agents=4,
)

# `MAPF(scen)` :
#   1. lit la carte (matrice de Char) et la transforme en SimpleWeightedGraph,
#   2. lit le fichier .scen pour récupérer les coordonnées départ/arrivée,
#   3. convertit ces coordonnées en indices de sommets.
# `allow_diagonal_moves=false` (défaut)
mapf = MAPF(scen)
println("--- Instance ---")
println(mapf)
println("Nb sommets / arêtes  :  $(nv(mapf.graph)) / $(ne(mapf.graph))") # 176 arêtes => 64 boucles + 112 arêtes de mouvement
println(
    "départs, arrivées par agents :  $([(d, a) for (d, a) in zip(mapf.departures, mapf.arrivals)])",
)

# `vectorize_weights` => triangle supérieur de la matrice de poids :
# une valeur par arête non orientée, dans un ordre fixe.
# Il définira l'indexation de θ.
w = vectorize_weights(mapf.graph)

# Plus courts chemins indépendants 
sol_indep = independent_dijkstra(mapf)
println("\n--- Plus courts chemins indépendants ---")
for (a, path) in enumerate(sol_indep.paths)
    println("agent $a (T=$(length(path))) : ", path)
end
println("faisable     : ", is_feasible(sol_indep, mapf))
println("sum_of_costs : ", sum_of_costs(sol_indep, mapf))

# Prioritize planning (cooperative A*)
sol_coop = cooperative_astar(mapf)
println("\n--- Cooperative A* (poids unitaires, ordre 1:A) ---")
for (a, path) in enumerate(sol_coop.paths)
    println("agent $a (T=$(length(path))) : ", path)
end
println("faisable     : ", is_feasible(sol_coop, mapf))
println("sum_of_costs : ", sum_of_costs(sol_coop, mapf))

# ================
# Prérequis : avoir lancé une fois `julia script/import_benchmark.jl`.
# ================
# `Solution(scen)` télécharge et parse la meilleure solution connue
# output : `Solution` = `Vector{Vector{Int}}` : un chemin par agent (chemin = suite des sommets visités)
sol_opt = Solution(scen)

println("\n--- Solution optimale (tracker) ---")
for (a, path) in enumerate(sol_opt.paths)
    println("agent $a (T=$(length(path))) : ", path)
end
println("faisable     : ", is_feasible(sol_opt, mapf))
println("sum_of_costs : ", sum_of_costs(sol_opt, mapf))

# ÉTAPE 2 — Dataset : les features X
# Découpage par type_id (et pas aléatoire) : les instances d'un même type_id
# partagent les mêmes agents, un split aléatoire fuiterait.
type_ids_train = 1:18
type_ids_val = 19:21
type_ids_test = 22:25
nb_agents = 4
train_scens = [
    BenchmarkScenario(; instance="empty-8-8", scen_type="even", type_id, agents=nb_agents)
    for type_id in type_ids_train
]
val_scens = [
    BenchmarkScenario(; instance="empty-8-8", scen_type="even", type_id, agents=nb_agents)
    for type_id in type_ids_val
]
test_scens = [
    BenchmarkScenario(; instance="empty-8-8", scen_type="even", type_id, agents=nb_agents)
    for type_id in type_ids_test
]

# Arêtes du triangle supérieur, dans l'ordre exact de `vectorize_weights`
# (colonne-major). Cet ordre indexera θ, ce qui garantit qu'un θ prédit sera
# réinjectable tel quel dans `replace_weights` à l'inférence.
function edge_list(graph)
    W = graph.weights
    rows = rowvals(W)
    list = Tuple{Int,Int}[]
    for j in axes(W, 2), k in nzrange(W, j)
        i = rows[k]
        i <= j && push!(list, (i, j))
    end
    return list
end

const FEATURE_NAMES = ["wait", "dist_dep", "dist_arr", "detour", "progress", "trip"]

# Matrice (nb arêtes) × 6 pour un agent allant de `dep` à `arr`.
# On utilise les distances exactes dans le graphe (Dijkstra depuis le départ et
# depuis l'arrivée) et non Manhattan : ça reste juste sur les cartes à obstacles.
function agent_features(graph, edges, dep, arr)
    from_dep = dijkstra(graph, dep).dists     # dist(dep, ·)
    to_arr = dijkstra(graph, arr).dists       # dist(·, arr), graphe non orienté
    trip = from_dep[arr]
    scale = maximum(filter(isfinite, to_arr))
    x = zeros(Float32, length(edges), length(FEATURE_NAMES))
    for (e, (u, v)) in enumerate(edges)
        w = get_weight(graph, u, v)
        # détour induit par l'usage de l'arête, dans son meilleur sens.
        # Vaut 0 ssi l'arête est sur un plus court chemin de l'agent.
        detour = min(from_dep[u] + w + to_arr[v], from_dep[v] + w + to_arr[u]) - trip
        x[e, 1] = u == v                                    # boucle d'attente
        x[e, 2] = min(from_dep[u], from_dep[v]) / scale      # distance au départ
        x[e, 3] = min(to_arr[u], to_arr[v]) / scale          # distance à l'arrivée
        x[e, 4] = detour / scale
        x[e, 5] = abs(to_arr[u] - to_arr[v]) / scale         # rapproche du but ou latérale
        x[e, 6] = trip / scale                               # longueur du trajet
    end
    return x
end

# X d'une instance : un vecteur de A matrices (nb arêtes) × 6.
function get_xs_from_scen(scen::BenchmarkScenario)
    mapf = MAPF(scen)
    edges = edge_list(mapf.graph)
    return [
        agent_features(mapf.graph, edges, dep, arr) for
        (dep, arr) in zip(mapf.departures, mapf.arrivals)
    ]
end

X_train = get_xs_from_scen.(train_scens)
X_val = get_xs_from_scen.(val_scens)
X_test = get_xs_from_scen.(test_scens)

# Vérifications
x1 = X_train[1][1]
println("\n--- Features ---")
println(
    "instances train/val/test : $(length(X_train)) / $(length(X_val)) / $(length(X_test))"
)
println("agents par instance      : ", length(X_train[1]))
println("taille de x par agent    : ", size(x1))
for (k, name) in enumerate(FEATURE_NAMES)
    col = @view x1[:, k]
    println(
        "  $(rpad(name, 9)) min=$(round(minimum(col); digits=3)) max=$(round(maximum(col); digits=3))",
    )
end
# `detour == 0` <=> arête sur un plus court chemin de l'agent 1.
mapf1 = MAPF(train_scens[1])
edges1 = edge_list(mapf1.graph)
on_shortest = [e for (e, d) in enumerate(x1[:, 4]) if d == 0]
println("arêtes à détour nul (agent 1) : ", [edges1[e] for e in on_shortest])
println("plus court chemin (agent 1)   : ", independent_dijkstra(mapf1).paths[1])

# ÉTAPE 3 — Dataset : les cibles Y
# y[e] = nombre de fois où le chemin emprunte l'arête e. Même indexation que X.
# Une attente (path[t] == path[t+1]) est une boucle (v,v), qui EXISTE dans le
# graphe avec un poids de 1 : elle est donc encodée comme n'importe quelle arête.
# Conséquence utile : θ · y == coût du chemin, exactement.
#
# Limite connue, à lever plus tard en passant au graphe temps-étendu : y dit
# COMBIEN de fois on attend, pas QUAND. Et le maximiseur (plus court chemin à
# poids positifs) n'emprunte jamais de boucle, donc la loss ne pourra pas
# atteindre 0 sur les instances dont la solution optimale contient des cycles. 

edge_index(edges) = Dict(e => k for (k, e) in enumerate(edges))

function encode_path(path, index)
    y = zeros(Float32, length(index))
    for t in 1:(length(path) - 1)
        u, v = minmax(path[t], path[t + 1])
        y[index[(u, v)]] += 1
    end
    return y
end

# Y d'une instance : un vecteur de A vecteurs de taille (nb arêtes).
function get_ys_from_scen(scen::BenchmarkScenario)
    index = edge_index(edge_list(MAPF(scen).graph))
    return [encode_path(path, index) for path in Solution(scen).paths]
end

Y_train = get_ys_from_scen.(train_scens)
Y_val = get_ys_from_scen.(val_scens)
Y_test = get_ys_from_scen.(test_scens)

# Vérifications
println("\n--- Cibles ---")
println("taille de y par agent : ", size(Y_train[1][1]))
println("solution : ", Solution(train_scens[1]).paths[1])
println("y : ", Y_train[1][1])
# 1. θ · y == coût, avec θ les vrais poids du graphe.
θ_true = vectorize_weights(mapf1.graph)
sol1 = Solution(train_scens[1])
cost_encoded = sum(sum(θ_true .* y) for y in Y_train[1])
println("θ·y = $cost_encoded   vs   sum_of_costs = $(sum_of_costs(sol1, mapf1))")

# ÉTAPE 4 — Décodage : de y vers un chemin temporel
# On repart de `dep` et on consomme les arêtes de y une par une, en suivant à
# chaque pas une arête incidente encore disponible. Une boucle (v,v) consommée
# = un pas d'attente.
#
# Sans ambiguïté tant que y décrit un chemin simple, ce qui est le cas des
# sorties du maximiseur. Avec des attentes, y dit combien de fois on attend mais
# pas quand : le décodage en place une valide, pas forcément celle d'origine.
# C'est la même perte d'information qu'à l'encodage.
function decode_path(y, edges, dep, arr)
    remaining = Dict{Tuple{Int,Int},Int}()
    for (k, e) in enumerate(edges)
        n = round(Int, y[k])
        n > 0 && (remaining[e] = n)
    end
    path = [dep]
    v = dep
    while !isempty(remaining)
        step = nothing
        for (e, _) in remaining
            if e[1] == v
                step = (e, e[2])
                break
            elseif e[2] == v
                step = (e, e[1])
                break
            end
        end
        isnothing(step) && break     # plus d'arête incidente disponible
        (e, next) = step
        remaining[e] -= 1
        remaining[e] == 0 && delete!(remaining, e)
        push!(path, next)
        v = next
    end
    (v == arr && isempty(remaining)) ||
        @warn "décodage incomplet" dep arr fin = v reste = length(remaining)
    return path
end

# Y d'une instance -> Solution MAPF.
# Pas de padding : `encode_path` donne déjà un vecteur de taille fixe (176),
# quelle que soit la longueur du chemin.
function decode_solution(ys, mapf)
    edges = edge_list(mapf.graph)
    paths = map(enumerate(ys)) do (a, y)
        decode_path(y, edges, mapf.departures[a], mapf.arrivals[a])
    end
    return Solution(paths)
end

println("\n--- Décodage ---")

# 1. Aller-retour sur des chemins simples : doit être exact.
index1 = edge_index(edges1)
roundtrip = all(
    decode_path(encode_path(p, index1), edges1, first(p), last(p)) == p for
    p in independent_dijkstra(mapf1).paths
)
println("decode(encode(p)) == p sur Dijkstra : ", roundtrip)

# 2. Reconstruction d'une Solution complète depuis Y.
sol_decoded = decode_solution(Y_train[1], mapf1)
for (a, path) in enumerate(sol_decoded.paths)
    println("agent $a : ", path)
end
println("faisable     : ", is_feasible(sol_decoded, mapf1))
println(
    "sum_of_costs : ",
    sum_of_costs(sol_decoded, mapf1),
    "  (optimal : ",
    sum_of_costs(sol1, mapf1),
    ")",
)

# ÉTAPE 5 — Le maximiseur
# InferOpt maximise θᵀy. On veut minimiser un coût, donc on pose coût = -θ, et
# le modèle sortira θ < 0 via -softplus.
#
# Piège : `PerturbedAdditive` ajoute un bruit εZ à θ, ce qui peut rendre
# certains coûts négatifs — et Dijkstra ne le supporte pas. On plancher donc les
# coûts à une petite valeur > 0. (Un vrai correctif demanderait le graphe
# temps-étendu, qui est un DAG et accepte les poids négatifs.)
const COST_FLOOR = 1e-3

function independent_shortest_path(θ; instance)
    (; graph, index, dep, arr) = instance
    weighted = replace_weights(graph, max.(-θ, COST_FLOOR))
    path = reconstruct_path(dijkstra(weighted, dep), dep, arr)
    return encode_path(path, index)
end

# Une instance du point de vue du maximiseur : un agent sur son graphe.
function agent_instances(scen::BenchmarkScenario)
    mapf = MAPF(scen)
    edges = edge_list(mapf.graph)
    index = edge_index(edges)
    return [
        (; graph=mapf.graph, index, dep, arr) for
        (dep, arr) in zip(mapf.departures, mapf.arrivals)
    ]
end

println("\n--- Maximiseur ---")
inst1 = agent_instances(train_scens[1])
# Avec θ = -(vrais poids), on doit retrouver independent_dijkstra.
same_as_dijkstra = all(
    independent_shortest_path(-θ_true; instance=inst1[a]) ==
    encode_path(independent_dijkstra(mapf1).paths[a], index1) for a in 1:nb_agents
)
println("θ = -w  =>  retrouve independent_dijkstra : ", same_as_dijkstra)

# ÉTAPE 6 — Modèle statistique et loss
# Le modèle voit une arête à la fois : Dense(6 => 16 => 1) appliqué colonne par
# colonne. Peu de paramètres, et ça généralise à un autre graphe.
# `permutedims` parce que Flux applique sur la 1re dimension et notre x est 176×6.
function build_model(hidden::Int=16)
    return Chain(
        permutedims,                    # 176×6 -> 6×176
        Dense(length(FEATURE_NAMES) => hidden, relu),
        Dense(hidden => 1),
        vec,                            # -> 176
        x -> -softplus.(x),             # θ < 0, donc coût = -θ > 0
    )
end

# Dataset à plat : un échantillon = un agent. L'ensemble réalisable étant un
# produit, les gradients sont identiques au cas « un échantillon = une instance ».
function flatten(scens, Xs, Ys)
    x = reduce(vcat, Xs)
    y = reduce(vcat, Ys)
    instances = reduce(vcat, agent_instances.(scens))
    return (; x, y, instances)
end

train = flatten(train_scens, X_train, Y_train)
val = flatten(val_scens, X_val, Y_val)
test = flatten(test_scens, X_test, Y_test)
println("\n--- Dataset à plat ---")
println(
    "échantillons train/val/test : $(length(train.x)) / $(length(val.x)) / $(length(test.x))",
)

# ÉTAPE 7 — Entraînement
function train_setup(initial_model, ε::Float64, nb_samples::Int, seed::Int, lr::Float64;)
    rng_state = copy(Random.default_rng())
    Random.seed!(seed)

    linear_maximizer = LinearMaximizer(independent_shortest_path)
    perturbed_maximizer = PerturbedAdditive(
        linear_maximizer; ε=ε, nb_samples=nb_samples, threaded=true
    )
    loss = FenchelYoungLoss(perturbed_maximizer)
    copy!(Random.default_rng(), rng_state)
    model = deepcopy(initial_model)
    opt = Flux.Adam(lr)
    return (; loss, model, opt)
end

function mean_loss(loss, model, data)
    return mean(
        loss(model(x), y; instance) for
        (x, y, instance) in zip(data.x, data.y, data.instances)
    )
end

function train_model(
    initial_model,
    train,
    val;
    nb_epochs::Int=50,
    ε::Float64=0.1,
    nb_samples::Int=10,
    seed::Int=0,
    lr::Float64=1e-4,
    verbose::Bool=true,
)
    (; loss, model, opt) = train_setup(initial_model, ε, nb_samples, seed, lr)
    opt_state = Flux.setup(opt, model)

    train_losses = [mean_loss(loss, model, train)]
    val_losses = [mean_loss(loss, model, val)]
    best_model = deepcopy(model)
    best_val = val_losses[1]

    @showprogress for epoch in 1:nb_epochs
        epoch_loss = 0.0
        for (x, y, instance) in zip(train.x, train.y, train.instances)
            l, grads = Flux.withgradient(model) do m
                loss(m(x), y; instance)
            end
            epoch_loss += l
            Flux.update!(opt_state, model, grads[1])
        end
        push!(train_losses, epoch_loss / length(train.x))
        push!(val_losses, mean_loss(loss, model, val))
        if val_losses[end] < best_val
            best_val = val_losses[end]
            best_model = deepcopy(model)
        end
        verbose &&
            epoch % 10 == 0 &&
            println(
                "  epoch $epoch : train=$(round(train_losses[end]; digits=4)) val=$(round(val_losses[end]; digits=4))",
            )
    end
    return (; model, best_model, train_losses, val_losses)
end

println("\n--- Entraînement ---")
initial_model = build_model()

# Sanity check : la loss doit être ≥ 0, et ≈ 0 si y est une sortie du maximiseur.
(; loss) = train_setup(initial_model, 0.1, 10, 0, 1e-5)
θ0 = initial_model(train.x[1])
y_self = independent_shortest_path(θ0; instance=train.instances[1])
nb_epochs = 500
result = train_model(initial_model, train, val; nb_epochs=nb_epochs)
# Courbes de loss
plt = plot(
    1:(nb_epochs + 1),
    result.train_losses;
    label="train",
    xlabel="epoch",
    ylabel="Fenchel-Young loss",
    title="Apprentissage ($nb_agents agents, empty-8-8)",
    linewidth=2,
)
plot!(plt, 1:(nb_epochs + 1), result.val_losses; label="validation", linewidth=2)
plot_path = joinpath(@__DIR__, "..", "losses.png")
savefig(plt, plot_path)
println("courbes : ", normpath(plot_path))

# ÉTAPE 8 — Inférence : prioritize planning où chaque agent a son 
# `cooperative_astar` du package ne convient pas : il lit les poids dans
# mapf.graph, donc les mêmes pour tous les agents. On refait sa boucle en
# repondérant le graphe par le θ de l'agent courant.
#
# `conflict_price` : le prix payé quand un agent doit passer par une case déjà
# réservée. Il doit dominer tout détour raisonnable, donc on le prend
# proportionnel à (nb de sommets) × (coût d'arête max) — ce qui le met
# automatiquement à l'échelle des coûts appris.
function prioritized_planning(mapf, θs, order; conflict_factor::Float64=1.0)
    (; departures, arrivals) = mapf
    reservation = Reservation()
    paths = Vector{Vector{Int}}(undef, length(departures))
    for a in order
        costs = max.(-θs[a], COST_FLOOR)
        graph_a = replace_weights(mapf.graph, costs)
        conflict_price = conflict_factor * nv(graph_a) * maximum(costs)
        dij = DijkstraStorage(graph_a)
        astar = TemporalAstarStorage(graph_a)
        dijkstra!(dij, graph_a, arrivals[a])   # heuristique exacte dans graph_a
        paths[a] = temporal_astar!(
            astar,
            graph_a,
            departures[a],
            arrivals[a];
            reservation,
            heuristic=dij.dists,
            conflict_price,
        )
        update_reservation!(reservation, paths[a], a, mapf)
    end
    return Solution(paths)
end

# ÉTAPE 9 — Métriques
# On évalue toujours avec les VRAIS poids (sum_of_costs), pas avec θ : θ n'est
# qu'un moyen d'orienter les chemins, l'objectif reste le coût réel.
function evaluate(model, scens; seed::Int=0)
    rng = MersenneTwister(seed)
    rows = map(scens) do scen
        mapf = MAPF(scen)
        sol_ref = Solution(scen)
        optimal = sum_of_costs(sol_ref, mapf)
        order = randperm(rng, length(mapf.departures))

        θs = [model(x) for x in get_xs_from_scen(scen)]
        sol_dfl = prioritized_planning(mapf, θs, order)
        sol_coop = cooperative_astar(mapf, order)
        sol_ind = independent_dijkstra(mapf)

        gap(sol) = (sum_of_costs(sol, mapf) - optimal) / optimal
        return (;
            dfl_feasible=is_feasible(sol_dfl, mapf),
            dfl_gap=gap(sol_dfl),
            dfl_conflicts=sum_of_conflicts(sol_dfl, mapf),
            coop_feasible=is_feasible(sol_coop, mapf),
            coop_gap=gap(sol_coop),
            ind_feasible=is_feasible(sol_ind, mapf),
            ind_gap=gap(sol_ind),
            θs,
            sol_dfl,
            sol_coop,
            sol_ind,
            sol_ref,
        )
    end
    return rows
end

function report(name, rows)
    println("\n--- $name ($(length(rows)) instances) ---")
    for (label, feas, g) in (
        ("DFL (θ appris)", :dfl_feasible, :dfl_gap),
        ("Cooperative A*", :coop_feasible, :coop_gap),
        ("Dijkstra indép.", :ind_feasible, :ind_gap),
    )
        f = mean(getfield.(rows, feas))
        gaps = getfield.(rows, g)
        println(
            "  $(rpad(label, 16)) faisable=$(round(100f; digits=1))%  " *
            "gap moyen=$(round(100 * mean(gaps); digits=2))%  " *
            "gap max=$(round(100 * maximum(gaps); digits=2))%",
        )
    end
    println("  conflits DFL restants : ", sum(getfield.(rows, :dfl_conflicts)))
end

test_rows = evaluate(result.best_model, test_scens)
report("Test", test_rows)
report("Train", evaluate(result.best_model, train_scens))

# ÉTAPE 10 — Visualisation
# `plot_mapf` reconstruit l'instance depuis le scénario : on lui passe le
# BenchmarkScenario et une Solution du MÊME scénario.
# Passer `video_path="....mp4"` à la place de `time` enregistre l'animation.
function save_solutions(scen, row, dir; time::Integer=3, video_path=nothing)
    mkpath(dir)
    for (label, sol) in (
        ("optimal", row.sol_ref),
        ("dfl", row.sol_dfl),
        ("coop", row.sol_coop),
        ("dijkstra", row.sol_ind),
    )
        if isnothing(video_path)
            fig = plot_mapf(scen, sol; time=time)
        else
            video_path_sol = joinpath(dir, "$(scen.scen_type)-$(scen.type_id)_$label.mp4")
            fig = plot_mapf(scen, sol; video_path=video_path_sol)
        end
        CairoMakie.save(joinpath(dir, "$(scen.scen_type)-$(scen.type_id)_$label.png"), fig)
    end
    return dir
end

figures = save_solutions(
    test_scens[1],
    test_rows[1],
    joinpath(@__DIR__, "..", "figures");
    video_path=joinpath(@__DIR__, "..", "figures"),
)
println("\nfigures : ", normpath(figures))

