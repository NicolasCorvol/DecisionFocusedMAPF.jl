# features.jl
#
# Feature engineering du graphe : construction des matrices X (une par agent)
# utilisées comme entrée du modèle statistique.
#
# Trois familles de features, fusionnées en un seul jeu de colonnes :
#   - features "topologiques" : relatifs au graphe dans son ensemble sans considérer les agents
#   - features "de base"    : une ligne par ARÊTE du graphe (comme avant).
#   - features "avancées"   : une valeur par AGENT (distances, MDD, conflits),
#                             diffusée (broadcast) sur toutes les arêtes de cet
#                             agent pour pouvoir être concaténée aux premières.
#
# `get_xs_from_scen(scen; advanced=false, topo = false)` bascule entre les 3 : par défaut
# on retrouve exactement le comportement d'origine (6 colonnes par arête) ;
# `advanced=true` ajoute les 26 colonnes avancées (32 colonnes au total) ;
# `topo=true` ajoute les 15 colonnes.
# Dépendances attendues dans l'environnement appelant :
#   using MultiAgentPathFinding
#   using MultiAgentPathFinding: dijkstra
#   using SimpleWeightedGraphs: get_weight
#   using Graphs: nv
#   using SparseArrays: rowvals, nzrange
#   using Statistics: mean

# =============================================================================
# Features topologiques (par graphe)
# =============================================================================

# =============================================================================
# Features globales de la carte (topologie pure, un vecteur par graphe)
# =============================================================================

# Dépendances additionnelles nécessaires :
#   using Graphs: nv, ne, degree, connected_components, articulation,
#                 biconnected_components, core_number, gdistances,
#                 laplacian_spectrum
#   using Statistics: mean, std
using Graphs
const GRAPH_FEATURE_NAMES = [
    "num_vertices", "num_edges", "density",                                  # 1-3
    "degree_mean", "degree_std", "degree_max", "degree_min",                 # 4-7
    "articulation_ratio",                                                    # 8
    "biconnected_components_count",                                         # 9
    "coreness_mean", "coreness_max",                                         # 10-11
    "cyclomatic_number",                                                     # 12
    "num_connected_components",                                             # 13
    "spectral_gap",                                                          # 14
    "diameter_approx",                                                       # 15
]

function topological_features_all_agents(graph)
    n = nv(graph) 
    m = ne(graph)

    # 1-3. taille / densité
    density = n > 1 ? (2 * m) / (n * (n - 1)) : 0.0

    # 4-7. distribution du degré
    g_topology = deepcopy(graph)
for v in vertices(g_topology)
    rem_edge!(g_topology, v, v)  # enlève les self-loops juste pour le calcul des features
end

    degs = degree(g_topology)
    deg_mean = mean(degs)
    deg_std = std(degs)
    deg_max = maximum(degs)
    deg_min = minimum(degs)

    # 8. points d'articulation (goulots durs : leur retrait déconnecte le graphe)
    arts = articulation(g_topology)
    articulation_ratio = length(arts) / n

    # 9. composantes biconnexes (plus il y en a de petites, plus la carte est
    #    "en couloirs" ; peu de grosses composantes = carte ouverte)
    bcc = biconnected_components(g_topology)
    n_bcc = length(bcc)

    # 10-11. k-core : sépare zones denses (cœur élevé) de culs-de-sac/couloirs
    #    fins (cœur faible)
    cores = core_number(g_topology)
    core_mean = mean(cores)
    core_max = maximum(cores)

    # 12-13. redondance de chemins (nombre cyclomatique) et connexité globale
    ccs = connected_components(g_topology)
    n_cc = length(ccs)
    cyclomatic = m - n + n_cc

    # 14. gap spectral (connectivité algébrique = λ2 du Laplacien) : mesure la
    #    présence de bottlenecks globaux, indépendamment des shortest paths
    spec_gap = try
        vals = sort(laplacian_spectrum(g_topology))
        length(vals) > 1 ? Float64(vals[2]) : 0.0
    catch
        0.0
    end

    # 15. diamètre approché par double balayage BFS (2 BFS, pas d'APSP)
    diam = try
        d0 = gdistances(g_topology, 1)
        u = argmax(d0)
        d1 = gdistances(g_topology, u)
        Float64(maximum(filter(isfinite, d1)))
    catch
        0.0
    end

    return Float32[
        n, m, density,
        deg_mean, deg_std, deg_max, deg_min,
        articulation_ratio,
        n_bcc,
        core_mean, core_max,
        cyclomatic,
        n_cc,
        spec_gap,
        diam,
    ]
end
# =============================================================================
# Features de base (par arête)
# =============================================================================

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
# Retourne aussi (from_dep, to_arr) pour réutilisation par les features avancées.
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
    return x, from_dep, to_arr
end

# =============================================================================
# Features avancées (par agent, gardées séparées des features par arête)
# =============================================================================

# Le graphe contient une boucle d'attente sur chaque sommet (coût 1), donc
# attendre ne permet aucune "marge" sur un chemin déjà optimal : un sommet sur
# un plus court chemin de dep à arr n'apparaît qu'à UN SEUL niveau, exactement
# t = dist(dep, v). Niveau t (0..T) = { v : dist(dep,v) == t  ET  dist(v,arr) == T-t }.
function build_mdd(from_dep::Vector, to_arr::Vector, T::Int)
    levels = [Int[] for _ in 0:T]
    for v in eachindex(from_dep)
        d = from_dep[v]
        if isfinite(d) && d <= T && to_arr[v] == T - d
            push!(levels[Int(d) + 1], v)
        end
    end
    return levels
end

mdd_vertices(levels) = Set(v for level in levels for v in level)

edge_exists(graph, u, v) = u == v || get_weight(graph, u, v) > 0

const ADVANCED_FEATURE_NAMES = [
    "dist_graph_sg",                                                              # 1
    "start_dist_max", "start_dist_min", "start_dist_mean",                        # 2
    "goal_dist_max", "goal_dist_min", "goal_dist_mean",                           # 3
    "mdd_width_sum",                                                              # 4
    "mdd_inner_width_max", "mdd_inner_width_min", "mdd_inner_width_mean",         # 5
    "mdd_unit_width_count",                                                       # 6
    "others_mdd_contains_s",                                                      # 7
    "others_mdd_contains_g",                                                      # 8
    "own_mdd_contains_other_s",                                                   # 9
    "own_mdd_contains_other_g",                                                   # 10
    "vertex_conflict_pairs", "vertex_conflict_raw",                               # 11a
    "edge_conflict_pairs", "edge_conflict_raw",                                   # 11b
    "cardinal_conflict_pairs", "cardinal_conflict_raw",                           # 11c
    "mdd_shared_locations",                                                       # 12
]

const ADVANCED_FEATURE_NAMES_TOPO = vcat( ADVANCED_FEATURE_NAMES    , GRAPH_FEATURE_NAMES)

# Features avancées pour TOUS les agents d'un scénario (une passe : MDD et
# distances sont partagés entre les 26 features de chaque agent).
# `from_deps`/`to_arrs` peuvent être réutilisés depuis `agent_features` pour
# éviter de relancer Dijkstra.
function advanced_features_all_agents(mapf, from_deps, to_arrs)
    A = length(mapf.departures)
    T = Vector{Int}(undef, A)
    levels = Vector{Vector{Vector{Int}}}(undef, A)   # levels[i][t+1] = niveau t de MDD_i
    mddset = Vector{Set{Int}}(undef, A)

    for i in 1:A
        T[i] = Int(from_deps[i][mapf.arrivals[i]])
        levels[i] = build_mdd(from_deps[i], to_arrs[i], T[i])
        mddset[i] = mdd_vertices(levels[i])
    end

    return [
        advanced_agent_features(mapf, i, from_deps, to_arrs, T, levels, mddset) for i in 1:A
    ]
end

function advanced_agent_features(mapf, i, from_dep, to_arr, T, levels, mddset)
    A = length(mapf.departures)
    others = [j for j in 1:A if j != i]
    dep_i, arr_i = mapf.departures[i], mapf.arrivals[i]

    # 1. distance dans le graphe entre s_i et g_i
    dg = T[i]

    # 2-3. distances aux starts / goals des autres agents
    if isempty(others)
        start_stats = (0.0, 0.0, 0.0)
        goal_stats = (0.0, 0.0, 0.0)
    else
        sd = [from_dep[i][mapf.departures[j]] for j in others]
        gd = [to_arr[i][mapf.arrivals[j]] for j in others]
        start_stats = (maximum(sd), minimum(sd), mean(sd))
        goal_stats = (maximum(gd), minimum(gd), mean(gd))
    end

    # 4-6. largeurs de MDD_i
    widths = length.(levels[i])
    width_sum = sum(widths)
    inner = length(widths) > 2 ? widths[2:(end - 1)] : Int[]
    inner_stats = isempty(inner) ? (0, 0, 0.0) : (maximum(inner), minimum(inner), mean(inner))
    unit_width_count = count(==(1), widths)

    # 7-10. appartenance croisée s_i / g_i <-> MDD des autres agents
    others_contains_s = count(j -> dep_i in mddset[j], others)
    others_contains_g = count(j -> arr_i in mddset[j], others)
    own_contains_other_s = count(j -> mapf.departures[j] in mddset[i], others)
    own_contains_other_g = count(j -> mapf.arrivals[j] in mddset[i], others)

    # 11. conflits entre MDD_i et MDD des autres agents
    vertex_pairs = edge_pairs = cardinal_pairs = 0
    vertex_raw = edge_raw = cardinal_raw = 0
    for j in others
        Tmin = min(T[i], T[j])
        has_vertex = has_edge = has_cardinal = false
        for t in 0:Tmin
            Li, Lj = levels[i][t + 1], levels[j][t + 1]
            nshared = length(intersect(Li, Lj))
            if nshared > 0
                vertex_raw += nshared
                has_vertex = true
                if length(Li) == 1 && length(Lj) == 1
                    cardinal_raw += 1
                    has_cardinal = true
                end
            end
            if t < Tmin
                Li1, Lj1 = levels[i][t + 2], levels[j][t + 2]
                for u in Li, v in Li1
                    if u != v && edge_exists(mapf.graph, u, v) && (v in Lj) && (u in Lj1)
                        edge_raw += 1
                        has_edge = true
                        if length(Li) == 1 && length(Li1) == 1 && length(Lj) == 1 && length(Lj1) == 1
                            cardinal_raw += 1
                            has_cardinal = true
                        end
                    end
                end
            end
        end
        vertex_pairs += has_vertex
        edge_pairs += has_edge
        cardinal_pairs += has_cardinal
    end

    # 12. sommets de MDD_i partagés avec au moins un autre agent
    shared_locations = isempty(others) ? 0 :
        count(v -> any(j -> v in mddset[j], others), mddset[i])

    return Float32[
        dg,
        start_stats...,
        goal_stats...,
        width_sum,
        inner_stats...,
        unit_width_count,
        others_contains_s, others_contains_g,
        own_contains_other_s, own_contains_other_g,
        vertex_pairs, vertex_raw,
        edge_pairs, edge_raw,
        cardinal_pairs, cardinal_raw,
        shared_locations,
    ]
end

# =============================================================================
# Point d'entrée unique
# =============================================================================

# X d'une instance :
#   - `advanced=false` (défaut) : vecteur de A matrices (nb arêtes) × 6,
#     comme avant — inchangé, rien à adapter côté appelant.
#   - `advanced=true` : vecteur de A NamedTuples `(; x, z)`, où `x` est la
#     même matrice (nb arêtes) × 6 et `z` le vecteur de 23 features avancées
#     de l'agent (une valeur par info, pas répétée par arête). Les deux
#     échelles d'information (par-arête / par-agent) restent séparées ; c'est
#     au modèle de décider comment les recombiner (ex. pooling sur `x` avant
#     de concaténer `z`).
#   - `topo=false` (défaut) : vecteur de A matrices (nb arêtes) × 6,
#     comme avant — inchangé, rien à adapter côté appelant.
#   - `topo=true` : vecteur de A NamedTuples `(; x, z)`, où `x` est la
#     même matrice (nb arêtes) × 6 et `z` le vecteur de 15 (+ 23 features avancées si il y a)
#     de l'agent (une valeur par info, pas répétée par arête). 

function get_xs_from_scen(scen::BenchmarkScenario;
    advanced::Bool=false,
    topo::Bool=false)

    mapf = MAPF(scen)
    edges = edge_list(mapf.graph)

    base = Vector{Matrix{Float32}}(undef, length(mapf.departures))
    from_deps = Vector{Vector{Float64}}(undef, length(mapf.departures))
    to_arrs = Vector{Vector{Float64}}(undef, length(mapf.departures))

    for (a, (dep, arr)) in enumerate(zip(mapf.departures, mapf.arrivals))
        x, from_dep, to_arr = agent_features(mapf.graph, edges, dep, arr)
        base[a] = x
        from_deps[a] = from_dep
        to_arrs[a] = to_arr
    end

    if !advanced && !topo
        return base
    end

    adv = advanced ? advanced_features_all_agents(mapf, from_deps, to_arrs) : nothing
    top = topo ? topological_features_all_agents(mapf.graph) : nothing  # un seul vecteur pour tout le graphe

    if advanced && topo
        return [(; x, z=vcat(z, top)) for (x, z) in zip(base, adv)]
    elseif advanced
        return [(; x, z) for (x, z) in zip(base, adv)]
    elseif topo
        return [(; x, z=top) for x in base]
    else
        return base
    end
end