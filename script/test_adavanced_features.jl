using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

#ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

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
using Statistics: mean, std
using ProgressMeter: @showprogress
using Plots
using CairoMakie: CairoMakie

include(joinpath(@__DIR__, "..", "src/Features.jl"))

scen = BenchmarkScenario(;
    instance="empty-8-8",
    scen_type="even",
    type_id=1,
    agents=10,
)

mapf = MAPF(scen)
w = vectorize_weights(mapf.graph)

sol_indep = independent_dijkstra(mapf)
sol_coop = cooperative_astar(mapf)
sol_opt = Solution(scen)

type_ids_train = 1:18
type_ids_val = 19:21
type_ids_test = 22:25
nb_agents = 10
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

X_train = get_xs_from_scen.(train_scens; advanced=true, topo=true)
X_val = get_xs_from_scen.(val_scens; advanced=true, topo=true)
X_test = get_xs_from_scen.(test_scens; advanced=true, topo=true)

mapf1 = MAPF(train_scens[1])
edges1 = edge_list(mapf1.graph)

edge_index(edges) = Dict(e => k for (k, e) in enumerate(edges))

function encode_path(path, index)
    y = zeros(Float32, length(index))
    for t in 1:(length(path) - 1)
        u, v = minmax(path[t], path[t + 1])
        y[index[(u, v)]] += 1
    end
    return y
end

function get_ys_from_scen(scen::BenchmarkScenario)
    index = edge_index(edge_list(MAPF(scen).graph))
    return [encode_path(path, index) for path in Solution(scen).paths]
end

Y_train = get_ys_from_scen.(train_scens)
Y_val = get_ys_from_scen.(val_scens)
Y_test = get_ys_from_scen.(test_scens)

θ_true = vectorize_weights(mapf1.graph)
sol1 = Solution(train_scens[1])
index1 = edge_index(edges1)

const COST_FLOOR = 1e-3

function independent_shortest_path(θ; instance)
    (; graph, index, dep, arr) = instance
    weighted = replace_weights(graph, max.(-θ, COST_FLOOR))
    path = reconstruct_path(dijkstra(weighted, dep), dep, arr)
    return encode_path(path, index)
end

function agent_instances(scen::BenchmarkScenario)
    mapf = MAPF(scen)
    edges = edge_list(mapf.graph)
    index = edge_index(edges)
    return [
        (; graph=mapf.graph, index, dep, arr) for
        (dep, arr) in zip(mapf.departures, mapf.arrivals)
    ]
end

struct DFLModel
    edge_net
    agent_net
    combine_net
    z_mean::Vector{Float32}
    z_std::Vector{Float32}
end
Flux.@functor DFLModel (edge_net, agent_net, combine_net)

function (m::DFLModel)(input)
    (; x, z) = input
    z_norm = (z .- m.z_mean) ./ m.z_std
    hx = m.edge_net(permutedims(x))
    hz = m.agent_net(z_norm)
    hz_rep = repeat(hz, 1, size(hx, 2))
    combined = vcat(hx, hz_rep)
    out = m.combine_net(combined)
    return -softplus.(vec(out))
end

function build_model(
    z_mean::Vector{Float32},
    z_std::Vector{Float32};
    hidden_edge::Int=16,
    hidden_agent::Int=8,
    hidden_combine::Int=16,
)
    edge_net = Dense(length(FEATURE_NAMES) => hidden_edge, relu)
    agent_net = Dense(length(ADVANCED_FEATURE_NAMES_TOPO) => hidden_agent, leakyrelu)
    combine_net = Chain(
        Dense(hidden_edge + hidden_agent => hidden_combine, relu), Dense(hidden_combine => 1)
    )
    return DFLModel(edge_net, agent_net, combine_net, z_mean, z_std)
end

function flatten(scens, Xs, Ys)
    x = reduce(vcat, Xs)
    y = reduce(vcat, Ys)
    instances = reduce(vcat, agent_instances.(scens))
    return (; x, y, instances)
end

train = flatten(train_scens, X_train, Y_train)
val = flatten(val_scens, X_val, Y_val)
test = flatten(test_scens, X_test, Y_test)

# Normalisation de z : moyenne/écart-type calculés sur train UNIQUEMENT,
# réutilisés tels quels pour val/test/inférence (pas de fuite de données).
z_matrix_train = reduce(hcat, getfield.(train.x, :z))          # 23 × N
z_mean = vec(mean(z_matrix_train; dims=2))
z_std = vec(std(z_matrix_train; dims=2)) .+ 1.0f-6              # évite /0 si une colonne est constante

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

initial_model = build_model(z_mean, z_std)

(; loss) = train_setup(initial_model, 0.1, 10, 0, 1e-5)
θ0 = initial_model(train.x[1])
y_self = independent_shortest_path(θ0; instance=train.instances[1])
nb_epochs = 30
result = train_model(initial_model, train, val; nb_epochs=nb_epochs)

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
        dijkstra!(dij, graph_a, arrivals[a])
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

function evaluate(model, scens; seed::Int=0)
    rng = MersenneTwister(seed)
    rows = map(scens) do scen
        mapf = MAPF(scen)
        sol_ref = Solution(scen)
        optimal = sum_of_costs(sol_ref, mapf)
        order = randperm(rng, length(mapf.departures))

        θs = [model(x) for x in get_xs_from_scen(scen; advanced=true, topo=true)]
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

function save_solutions(scen, row, dir; time::Integer=3, video_path=nothing)
    mkpath(dir)
    for (label, sol) in (
        ("optimal", row.sol_ref),
        ("dfl", row.sol_dfl),
        ("coop", row.sol_coop),
        ("dijkstra", row.sol_ind),
    )
        fig = plot_mapf(scen, sol; video_path=video_path)
        CairoMakie.save(joinpath(dir, "$(scen.scen_type)-$(scen.type_id)_$label.png"), fig)
    end
    return dir
end

figures = save_solutions(test_scens[1], test_rows[1], joinpath(@__DIR__, "..", "figures"))