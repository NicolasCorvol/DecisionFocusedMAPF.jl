using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

# =============================================================================
# Ligne de commande
# =============================================================================
#
# Le pipeline lit sa configuration dans ENV au moment de son inclusion, donc on
# traduit les options en variables d'environnement AVANT de l'inclure. Les deux
# voies restent donc utilisables, la ligne de commande l'emportant.

const USAGE = """
Usage : julia --project=. script/experiment.jl [options] [tag]

  -i, --instance SPEC    carte(s) d'entraînement. Une ou plusieurs, avec des
                         tailles propres à chacune si besoin :
                           maze-32-32-4
                           room-32-32-4,random-32-32-10
                           empty-16-16@40-60:10+room-32-32-4@20-30:5
                         (séparateur `+` dès qu'on utilise `@`)
      --test-instance S  carte(s) de test, si différentes de l'entraînement.
                         C'est l'expérience de généralisation : le test prend
                         alors les type_ids 1:N au lieu de prolonger la
                         numérotation, puisqu'aucune fuite n'est possible.
  -a, --agents SPEC      tailles par défaut, pour les cartes sans `@` :
                           20,25,30   20-30   20-30:2   20:30   20-24,30
  -e, --epochs N         epochs d'entraînement                 (défaut 30)
      --eps X            amplitude de la perturbation          (défaut 0.05)
      --samples N        échantillons de perturbation          (défaut 10)
      --lr X             pas d'apprentissage                   (défaut 1e-3)
      --train N          nombre de type_ids d'entraînement     (défaut 18)
      --val N            nombre de type_ids de validation      (défaut 3)
      --test N           nombre de type_ids de test            (défaut 4)
      --eval-every N     évaluer le test tous les N epochs     (défaut 5)
  -t, --tag NOM          suffixe du dossier de résultats
  -h, --help             affiche ce message

Exemples :
  julia --project=. script/experiment.jl -i maze-32-32-4 -a 20-30:5 -e 20 --eps 0.02 -t maze1

  julia --project=. script/experiment.jl -t generalisation -e 25 --eps 0.02 \\
    -i "empty-16-16@40-60:10+room-32-32-4@20-30:5+random-32-32-10@30-50:10" \\
    --test-instance "maze-32-32-4@20-30:5"

Les variables d'environnement de même rôle restent reconnues : INSTANCE,
TEST_INSTANCE, AGENTS, NB_EPOCHS, EPS, NB_SAMPLES, LR, N_TRAIN, N_VAL, N_TEST,
EVAL_EVERY.
"""

const OPTIONS = Dict(
    "-i" => "INSTANCE", "--instance" => "INSTANCE",
    "--test-instance" => "TEST_INSTANCE",
    "-a" => "AGENTS", "--agents" => "AGENTS",
    "-e" => "NB_EPOCHS", "--epochs" => "NB_EPOCHS",
    "--eps" => "EPS",
    "--samples" => "NB_SAMPLES",
    "--lr" => "LR",
    "--train" => "N_TRAIN",
    "--val" => "N_VAL",
    "--test" => "N_TEST",
    "--eval-every" => "EVAL_EVERY",
)

function parse_cli!(args)
    tag = ""
    i = 1
    while i <= length(args)
        arg = args[i]
        # forme --clé=valeur
        key, inline = occursin('=', arg) ? split(arg, '='; limit=2) : (arg, nothing)
        if key in ("-h", "--help")
            println(USAGE)
            exit(0)
        elseif key in ("-t", "--tag")
            tag = something(inline, get(args, i + 1, nothing))
            isnothing(tag) && error("$key attend une valeur\n\n$USAGE")
            i += isnothing(inline) ? 2 : 1
        elseif haskey(OPTIONS, key)
            value = something(inline, get(args, i + 1, nothing))
            isnothing(value) && error("$key attend une valeur\n\n$USAGE")
            ENV[OPTIONS[key]] = value
            i += isnothing(inline) ? 2 : 1
        elseif startswith(key, "-")
            error("option inconnue : $key\n\n$USAGE")
        else
            tag = arg              # tag positionnel, compatible avec l'usage précédent
            i += 1
        end
    end
    return String(tag)
end

const TAG = parse_cli!(ARGS)

include(joinpath(@__DIR__, "temporal_pipeline.jl"))
include(joinpath(@__DIR__, "temporal_diagnostics.jl"))

using Dates
using Statistics: median
using CSV
using DataFrames

# =============================================================================
# Expérience complète, archivée
# =============================================================================
#
# Le dossier de résultats est créé et AFFICHÉ avant tout calcul, pour qu'on
# puisse le retrouver quand le job tourne sur le cluster :
#
#   results/<date>_<carte>_<tag>/
#     config.txt        hyperparamètres et découpage, écrits immédiatement
#     log.txt           tout ce qui s'affiche
#     metrics.csv       une ligne par (modèle, epoch) : losses, gap de test,
#                       faisabilité, rappel des attentes
#     summary.csv       tableau final, une ligne par méthode
#     gaps_test.csv     un gap par instance de TEST et par méthode
#     plots/*.png
#
# On ne mesure et n'archive que le TEST : le train ne sert qu'aux courbes de loss.

const EVAL_EVERY = parse(Int, get(ENV, "EVAL_EVERY", "5"))

function make_results_dir(tag)
    stamp = Dates.format(now(), "yyyy-mm-dd_HHMMSS")
    label = CROSS_MAP ? "$(INSTANCE)_to_$(maps_label(TEST_MAPS))" : INSTANCE
    name = isempty(tag) ? "$(stamp)_$(label)" : "$(stamp)_$(label)_$(tag)"
    dir = normpath(joinpath(@__DIR__, "..", "results", name))
    mkpath(joinpath(dir, "plots"))
    mkpath(joinpath(dir, "plots", "solutions"))
    return dir
end

const RESULTS = make_results_dir(TAG)
const LOGFILE = open(joinpath(RESULTS, "log.txt"), "w")

logln(args...) = (println(args...); println(LOGFILE, args...); flush(LOGFILE))

# Les fonctions de diagnostic écrivent sur stdout ; on les enveloppe pour
# archiver leur sortie sans les modifier. L'affichage arrive d'un bloc à la fin
# de l'appel, ce qui est sans importance : ces fonctions sont rapides.
function logged(f)
    result = nothing
    mktemp() do path, io
        redirect_stdout(io) do
            result = f()
        end
        flush(io)
        txt = read(path, String)
        print(txt)
        print(LOGFILE, txt)
        flush(LOGFILE)
    end
    return result
end

saveplot(plt, name) = savefig(plt, joinpath(RESULTS, "plots", name))
savetable(df, name) = CSV.write(joinpath(RESULTS, name), df)

println("\n=== résultats dans : $RESULTS ===\n")

# --- config, écrite avant tout calcul ----------------------------------------

const CONFIG = [
    "date" => string(now()),
    "cartes_train" => join(["$m$(c)" for (m, c) in TRAIN_MAPS], " "),
    "cartes_test" => join(["$m$(c)" for (m, c) in TEST_MAPS], " "),
    "generalisation" => CROSS_MAP,
    "agents_defaut" => string(collect(AGENT_COUNTS)),
    "type_ids_train" => string(TRAIN_IDS),
    "type_ids_val" => string(VAL_IDS),
    "type_ids_test" => string(TEST_IDS),
    "nb_epochs" => NB_EPOCHS,
    "eps" => EPS,
    "nb_samples" => NB_SAMPLES,
    "lr" => LR,
    "eval_every" => EVAL_EVERY,
    "horizon_factor" => HORIZON_FACTOR,
    "cost_floor" => COST_FLOOR,
    "edge_shift" => EDGE_SHIFT,
    "tag" => TAG,
]
open(joinpath(RESULTS, "config.txt"), "w") do io
    for (k, v) in CONFIG
        println(io, rpad(k, 18), " = ", v)
    end
end
logln("--- configuration ---")
for (k, v) in CONFIG
    logln("  ", rpad(k, 18), " = ", v)
end

# =============================================================================
# Visualisation
# =============================================================================
#
# Superposer 30 chemins sur une grille 32×32 est illisible. On passe donc par
# des cartes de CHALEUR par case, qui agrègent la solution entière :
#
#   - occupation : combien de couples (agent, instant) passent par la case.
#     Deux panneaux à échelle commune (DFL / cooperative A*) plus leur
#     différence en palette divergente — c'est là qu'on voit d'un coup d'œil
#     que le DFL étale les agents sur des couloirs alternatifs là où
#     cooperative A* les entonne tous au même endroit.
#   - attentes : combien de fois on attend sur la case. C'est la lecture
#     directe de la question temporelle.
#
# Et un nuage de points coût-par-agent DFL vs coop, avec la diagonale : chaque
# point sous la diagonale est un agent que le DFL a mieux servi.

grid_info(instance) = begin
    grid = read_benchmark_map(instance)
    (; vertex_to_coord) = parse_benchmark_map(grid)
    (; grid, vertex_to_coord, h=size(grid, 1), w=size(grid, 2))
end

# Valeurs indexées par sommet -> matrice h×w, NaN sur les obstacles.
function cell_matrix(values, gi)
    M = fill(NaN, gi.h, gi.w)
    for (v, (i, j)) in enumerate(gi.vertex_to_coord)
        M[i, j] = values[v]
    end
    return M
end

function visit_counts(sol, V)
    c = zeros(V)
    for p in sol.paths, v in p
        c[v] += 1
    end
    return c
end

function wait_counts(sol, V)
    c = zeros(V)
    for p in sol.paths, t in 1:(length(p) - 1)
        p[t] == p[t + 1] && (c[p[t]] += 1)
    end
    return c
end

cellplot(M; kwargs...) = heatmap(
    M; yflip=true, aspect_ratio=1, axis=false, ticks=false, framestyle=:none, kwargs...
)

function comparison_figure(gi, counts, V, labels, name; title="")
    mats = [cell_matrix(c, gi) for c in counts]
    # une solution sans aucune attente donne une matrice nulle : clims=(0,0) est
    # invalide pour GR, on plancher à 1.
    m = max(maximum(maximum(filter(!isnan, vec(M)); init=0.0) for M in mats), 1.0)
    panels = [
        cellplot(M; clims=(0, m), c=:viridis, title=l, colorbar=true) for
        (M, l) in zip(mats, labels)
    ]
    d = mats[1] .- mats[2]
    lim = max(maximum(abs, filter(!isnan, vec(d)); init=1.0), 1.0)
    push!(panels, cellplot(d; clims=(-lim, lim), c=:balance, title="DFL − Coop"))
    plt = plot(panels...; layout=(1, 3), size=(1250, 430), plot_title=title)
    saveplot(plt, joinpath("solutions", name))
    return plt
end

function cost_scatter(mapf, sol_dfl, sol_coop, name; title="")
    cd = [MultiAgentPathFinding.path_cost(p, mapf.graph) for p in sol_dfl.paths]
    cc = [MultiAgentPathFinding.path_cost(p, mapf.graph) for p in sol_coop.paths]
    m = max(maximum(cd), maximum(cc))
    plt = scatter(
        cc, cd; xlabel="coût cooperative A*", ylabel="coût DFL", legend=false,
        title=title, ms=4, alpha=0.7, size=(480, 460),
    )
    plot!(plt, [0, m], [0, m]; color=:black, ls=:dash)
    saveplot(plt, joinpath("solutions", name))
    return plt
end

# Coûts appris, moyennés sur les agents de l'instance : combien coûte-t-il de
# bouger depuis chaque case, et combien coûte-t-il d'y attendre.
function theta_figures(model, ctx, gi)
    (; layout) = ctx
    V, T = layout.V, layout.T
    move, deg, wait = zeros(V), zeros(V), zeros(V)
    wait_vs_t = zeros(T)
    for x in ctx.xs
        (; θ, η) = heads(model, x)
        c_move = -Float64.(θ[layout.move_row])
        for (k, (u, v)) in enumerate(layout.move_edges)
            move[u] += c_move[k]
            move[v] += c_move[k]
            deg[u] += 1
            deg[v] += 1
        end
        θw = Float64.(θ[layout.loop_row])
        c_wait = [-(θw[u] + Float64(η[(t - 1) * V + u])) for u in 1:V, t in 1:T]
        wait .+= vec(mean(c_wait; dims=2))
        wait_vs_t .+= vec(mean(c_wait; dims=1))
    end
    A = length(ctx.xs)
    move ./= max.(deg, 1)
    wait ./= A
    wait_vs_t ./= A

    p1 = cellplot(cell_matrix(move, gi); c=:viridis, title="coût de mouvement moyen")
    p2 = cellplot(cell_matrix(wait, gi); c=:viridis, title="coût d'attente moyen")
    saveplot(plot(p1, p2; layout=(1, 2), size=(900, 430)), "theta_heatmap.png")

    plt = plot(
        1:T, wait_vs_t; xlabel="pas de temps t", ylabel="coût d'attente moyen",
        legend=false, linewidth=2, title="Coût d'attente appris en fonction du temps",
    )
    hline!(plt, [0.0]; color=:red, ls=:dash)
    saveplot(plt, "wait_cost_vs_time.png")
    return (; move, wait, wait_vs_t)
end

# =============================================================================
# Données et modèles
# =============================================================================

logln("\n--- données ---")
train_ctx = build_contexts(make_scens(TRAIN_IDS))
val_ctx = build_contexts(make_scens(VAL_IDS))
test_ctx = build_contexts(make_scens(TEST_IDS, TEST_MAPS))
train, val, test = flatten(train_ctx), flatten(val_ctx), flatten(test_ctx)
for (label, ctxs) in ("train" => train_ctx, "test" => test_ctx)
    seen = String[]
    for ctx in ctxs
        ctx.scen.instance in seen && continue
        push!(seen, ctx.scen.instance)
        l = ctx.layout
        logln("  [$label] $(rpad(ctx.scen.instance, 16)) V=$(l.V) E=$(l.E) T=$(l.T) |θ|=$(l.n)")
    end
end
logln("  instances train/val/test : $(length(train_ctx)) / $(length(val_ctx)) / $(length(test_ctx))")
logln("  agents   train/val/test : $(length(train.x)) / $(length(val.x)) / $(length(test.x))")
logln("  attentes cibles en test : $(sum(sum(wait_block(y, i)) for (y, i) in zip(test.y, test.instances)) |> Int)")

z_mean, z_std = z_normalization(train)
Random.seed!(0)
model0 = generate_statistical_model(z_mean, z_std)
logged(() -> check_model(model0, train))

# Référence fixe : cooperative A* sur le test, calculée une fois.
coop_rows = baseline_rows(test_ctx)
coop_gap = mean(getfield.(coop_rows, :gap))
logln("\n  référence cooperative A* (test) : gap moyen $(round(100 * coop_gap; digits=2))%")

# --- entraînement, avec mesure du gap de test en cours de route --------------

metrics = DataFrame(;
    model=String[], epoch=Int[], train_loss=Float64[], val_loss=Float64[],
    test_gap_mean=Union{Missing,Float64}[], test_gap_median=Union{Missing,Float64}[],
    test_feasible=Union{Missing,Float64}[], test_wait_recall=Union{Missing,Float64}[],
    test_exact=Union{Missing,Float64}[],
)

function evaluate_epoch!(label, epoch, tl, vl, model)
    full = epoch % EVAL_EVERY == 0 || epoch == NB_EPOCHS
    if !full
        push!(metrics, (label, epoch, tl, vl, missing, missing, missing, missing, missing))
        return nothing
    end
    rows = evaluate_solutions(model, test_ctx)
    gaps = getfield.(rows, :gap)
    acc = accuracy_metrics(model, test)
    push!(metrics, (
        label, epoch, tl, vl, mean(gaps), median(gaps),
        mean(getfield.(rows, :feasible)), acc.recall[3], acc.exact,
    ))
    logln(
        "  [$label] epoch $(lpad(epoch, 3)) : train=$(round(tl; digits=4)) ",
        "val=$(round(vl; digits=4)) | gap test=$(round(100 * mean(gaps); digits=2))% ",
        "faisable=$(round(100 * mean(getfield.(rows, :feasible)); digits=1))% ",
        "| wait recall=$(round(100 * acc.recall[3]; digits=1))%",
    )
    return nothing
end

results = Dict{String,Any}()
for (label, freeze) in ("temporel" => false, "statique" => true)
    logln("\n--- entraînement : modèle $label ---")
    t0 = time()
    res = train_model(
        model0, train, val;
        freeze_eta=freeze, verbose=false,
        callback=(e, tl, vl, m) -> evaluate_epoch!(label, e, tl, vl, m),
    )
    logln("  terminé en $(round(time() - t0; digits=1)) s")
    results[label] = res
end
savetable(metrics, "metrics.csv")

models = ("temporel" => results["temporel"].best_model, "statique" => results["statique"].best_model)

# =============================================================================
# Résultats
# =============================================================================

logged() do
    print_maximizer_diagnostics("init", model0, ("test" => test,))
    for (label, m) in models
        print_maximizer_diagnostics(label, m, ("test" => test,))
    end
    print_accuracy(models, ("test" => test,))
    print_eta_stats(model0, results["temporel"].best_model, test)
end

series = logged() do
    compare_solutions(models, test_ctx, "Test")
end

# --- tableaux ----------------------------------------------------------------

summary = DataFrame(;
    methode=String[], faisable_pct=Float64[], gap_moyen_pct=Float64[],
    gap_median_pct=Float64[], gap_max_pct=Float64[], conflits=Int[], attentes=Int[],
)
per_instance = DataFrame(;
    methode=String[], carte=String[], type_id=Int[], agents=Int[], gap_pct=Float64[],
    faisable=Bool[], conflits=Int[], attentes=Int[], attentes_optimal=Int[],
)
for (label, model) in models
    rows = evaluate_solutions(model, test_ctx)
    gaps = getfield.(rows, :gap)
    push!(summary, (
        "DFL $label", 100 * mean(getfield.(rows, :feasible)), 100 * mean(gaps),
        100 * median(gaps), 100 * maximum(gaps), sum(getfield.(rows, :conflicts)),
        sum(getfield.(rows, :waits)),
    ))
    for (ctx, r) in zip(test_ctx, rows)
        push!(per_instance, (
            "DFL $label", ctx.scen.instance, ctx.scen.type_id,
            length(ctx.mapf.departures), 100 * r.gap,
            r.feasible, r.conflicts, r.waits, r.ref_waits,
        ))
    end
end
let gaps = getfield.(coop_rows, :gap)
    push!(summary, (
        "Cooperative A*", 100 * mean(getfield.(coop_rows, :feasible)), 100 * mean(gaps),
        100 * median(gaps), 100 * maximum(gaps), sum(getfield.(coop_rows, :conflicts)),
        sum(getfield.(coop_rows, :waits)),
    ))
    for (ctx, r) in zip(test_ctx, coop_rows)
        push!(per_instance, (
            "Cooperative A*", ctx.scen.instance, ctx.scen.type_id,
            length(ctx.mapf.departures), 100 * r.gap,
            r.feasible, r.conflicts, r.waits,
            sum(nb_waits.(Solution(ctx.scen).paths)),
        ))
    end
end
savetable(summary, "summary.csv")
savetable(per_instance, "gaps_test.csv")

logln("\n--- résumé (test) ---")
for r in eachrow(summary)
    logln(
        "  $(rpad(r.methode, 16)) faisable=$(lpad(round(r.faisable_pct; digits=1), 5))%  ",
        "gap moy=$(lpad(round(r.gap_moyen_pct; digits=2), 6))%  ",
        "médian=$(lpad(round(r.gap_median_pct; digits=2), 6))%  ",
        "max=$(lpad(round(r.gap_max_pct; digits=2), 6))%  ",
        "conflits=$(lpad(r.conflits, 4))  attentes=$(lpad(r.attentes, 5))",
    )
end

# --- graphiques ---------------------------------------------------------------

plt = plot(;
    xlabel="epoch", ylabel="Fenchel-Young loss",
    title="Entraînement : $INSTANCE",
)
for (label, res) in results
    plot!(plt, 0:NB_EPOCHS, res.train_losses; label="$label — train", linewidth=2)
    plot!(plt, 0:NB_EPOCHS, res.val_losses; label="$label — val", linewidth=2, ls=:dash)
end
saveplot(plt, "losses.png")

evo = plot(;
    xlabel="epoch", ylabel="gap de test vs optimal (%)",
    title="Gap de test — $(CROSS_MAP ? maps_label(TEST_MAPS) : INSTANCE)",
)
for (label, _) in models
    sub = dropmissing(metrics[metrics.model .== label, :], :test_gap_mean)
    plot!(evo, sub.epoch, 100 .* sub.test_gap_mean; label="DFL $label", linewidth=2, marker=:circle)
end
hline!(evo, [100 * coop_gap]; label="Cooperative A*", color=:black, ls=:dash)
saveplot(evo, "gap_evolution.png")

recall = plot(;
    xlabel="epoch", ylabel="rappel des attentes en test (%)",
    title="Attentes retrouvées au bon (u,t) — $(CROSS_MAP ? maps_label(TEST_MAPS) : INSTANCE)",
)
for (label, _) in models
    sub = dropmissing(metrics[metrics.model .== label, :], :test_wait_recall)
    plot!(recall, sub.epoch, 100 .* sub.test_wait_recall; label="DFL $label", linewidth=2, marker=:circle)
end
saveplot(recall, "wait_recall_evolution.png")

gap_boxplot(series, joinpath(RESULTS, "plots", "gaps_boxplot.png");
            title="Gap vs optimal — test ($(length(test_ctx)) instances)")

theta_figures(results["temporel"].best_model, test_ctx[1], grid_info(test_ctx[1].scen.instance))

# Quelques instances de test : occupation, attentes, coût par agent.
# Une figure par carte de test, sur sa première instance.
shown = String[]
for ctx in test_ctx
    ctx.scen.instance in shown && continue
    push!(shown, ctx.scen.instance)
    gi = grid_info(ctx.scen.instance)
    mapf = ctx.mapf
    A = length(mapf.departures)
    order = randperm(MersenneTwister(0), A)
    θs = [results["temporel"].best_model(x) for x in ctx.xs]
    sol_dfl = prioritized_planning(mapf, θs, ctx.layout, order)
    price = nv(mapf.graph) * maximum(mapf.graph.weights)
    sol_coop = cooperative_astar(mapf, order; conflict_price=price)
    name = "$(ctx.scen.instance)_$(ctx.scen.scen_type)-$(ctx.scen.type_id)_$(A)agents"
    ttl = "$(ctx.scen.instance) $(ctx.scen.scen_type)-$(ctx.scen.type_id), $A agents"
    comparison_figure(
        gi, (visit_counts(sol_dfl, ctx.layout.V), visit_counts(sol_coop, ctx.layout.V)),
        ctx.layout.V, ("DFL", "Cooperative A*"), "$(name)_occupation.png";
        title="Occupation — $ttl",
    )
    comparison_figure(
        gi, (wait_counts(sol_dfl, ctx.layout.V), wait_counts(sol_coop, ctx.layout.V)),
        ctx.layout.V, ("DFL", "Cooperative A*"), "$(name)_attentes.png";
        title="Attentes — $ttl",
    )
    cost_scatter(mapf, sol_dfl, sol_coop, "$(name)_couts.png"; title=ttl)
end

logln("\n=== résultats dans : $RESULTS ===")
close(LOGFILE)
