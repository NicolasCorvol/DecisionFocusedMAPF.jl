# =============================================================================
# Diagnostics de l'extension temporelle
# =============================================================================
#
# Fichier destiné à être `include`é depuis temporal_test.jl, dont il réutilise
# les fonctions et les imports. Il ne contient que des vérifications et de
# l'affichage : rien ici n'est utilisé par le pipeline d'entraînement.

using LinearAlgebra: dot
using Statistics: quantile
using Random: MersenneTwister, randperm

nb_waits(path) = count(t -> path[t] == path[t + 1], 1:(length(path) - 1))

# Réciproque exacte de `encode_temporal_path` : y est en bijection avec le
# chemin. Sert à vérifier l'encodage, le pipeline n'en a pas besoin.
function path_from_y(y, layout, dep)
    (; move_edges, V, Emove, T) = layout
    path = [dep]
    v = dep
    for t in 1:T
        k = findfirst(k -> y[move_pos(layout, k, t)] > 0, 1:Emove)
        if isnothing(k)
            u = findfirst(u -> y[wait_pos(layout, u, t)] > 0, 1:V)
            isnothing(u) && break
            @assert u == v "attente en $u alors qu'on est en $v à la date $t"
        else
            (a, b) = move_edges[k]
            @assert a == v || b == v "arête $((a,b)) non incidente à $v à la date $t"
            v = a == v ? b : a
        end
        push!(path, v)
    end
    return path
end

# Le θ correspondant aux VRAIS poids du graphe : coût 1 par mouvement, 1 par
# attente, aucune correction temporelle (η = 0).
function true_theta(ctx)
    (; layout, mapf) = ctx
    w_move = [mapf.graph.weights[u, v] for (u, v) in layout.move_edges]
    w_loop = [mapf.graph.weights[u, u] for u in 1:layout.V]
    return vcat(repeat(-w_move, layout.T), repeat(-w_loop, layout.T))
end

# --- Layout ------------------------------------------------------------------

# L'horizon doit couvrir toutes les cibles, sinon `encode_temporal_path` lève.
function check_layout(contexts)
    worst, ok = 0.0, true
    for ctx in contexts
        L = maximum(length.(Solution(ctx.scen).paths)) - 1
        worst = max(worst, L / ctx.layout.T)
        ok &= L <= ctx.layout.T
    end
    println(
        "\n[layout] tous les chemins tiennent dans T : $ok ",
        "(pire remplissage : $(round(100 * worst; digits=1))%)",
    )
    return ok
end

# --- Encodage ----------------------------------------------------------------

function check_encoding(ctx)
    (; layout, mapf) = ctx
    paths = Solution(ctx.scen).paths
    ys = ctx.ys
    A = length(paths)

    binary = all(all(v -> v == 0 || v == 1, y) for y in ys)
    lengths_ok = all(sum(ys[a]) == length(paths[a]) - 1 for a in 1:A)
    cost = sum(-dot(true_theta(ctx), y) for y in ys)
    waits_path = sum(nb_waits.(paths))
    waits_block = sum(sum(wait_block(ys[a], ctx.instances[a])) for a in 1:A)
    roundtrip = all(path_from_y(ys[a], layout, mapf.departures[a]) == paths[a] for a in 1:A)

    println("\n[encodage] y ∈ {0,1} : $binary   une coordonnée par transition : $lengths_ok")
    println("           -θ·y = $cost   vs   sum_of_costs = $(sum_of_costs(Solution(ctx.scen), mapf))")
    println("           attentes : chemins=$waits_path   bloc wait=$(Int(waits_block))")
    println("           bijection y <-> chemin sur les $A agents : $roundtrip")
    return nothing
end

# --- Maximiseur --------------------------------------------------------------

function check_maximizer(ctx)
    A = length(ctx.instances)
    θ0 = true_theta(ctx)
    dp_paths = [temporal_dp_path(θ0, inst) for inst in ctx.instances]
    ref = independent_dijkstra(ctx.mapf)

    same_len = all(length(dp_paths[a]) == length(ref.paths[a]) for a in 1:A)
    no_wait = all(nb_waits(p) == 0 for p in dp_paths)
    ŷ = [temporal_shortest_path(θ0; instance=inst) for inst in ctx.instances]
    enc_ok = all(
        path_from_y(ŷ[a], ctx.layout, ctx.mapf.departures[a]) == dp_paths[a] for a in 1:A
    )

    # Une seule coordonnée d'attente rendue très attractive => le DP attend
    # exactement là. Valide le DP, la convention de signe ET l'indexation.
    u = ctx.mapf.departures[1]
    θf = copy(θ0)
    θf[wait_pos(ctx.layout, u, 1)] += 5.0
    pf = temporal_dp_path(θf, ctx.instances[1])
    forced_ok = length(pf) >= 2 && pf[1] == u && pf[2] == u

    # Coûts d'attente tous négatifs => le DP remplit l'horizon. C'est la
    # dégénérescence que borne T et qu'interdit `u != arr`.
    θn = copy(θ0)
    θn[(ctx.layout.T * ctx.layout.Emove + 1):end] .= 1.0
    pn = temporal_dp_path(θn, ctx.instances[1])

    println("\n[maximiseur] θ = -w, η = 0 : même longueur que Dijkstra = $same_len, ",
            "aucune attente = $no_wait")
    println("             coût DP = $(sum(length.(dp_paths)) - A) vs ",
            "$(sum_of_costs(ref, ctx.mapf))   |   path_from_y(ŷ) == chemin = $enc_ok")
    println("             η très négatif en (u=$u, t=1) => attend là : $forced_ok ($pf)")
    println("             tous coûts d'attente à -1 => $(length(pn) - 1) transitions ",
            "(T=$(ctx.layout.T)), dont $(nb_waits(pn)) attentes")
    return nothing
end

# --- Features ----------------------------------------------------------------

# Statistiques par colonne sur tout le jeu, puis restreintes aux (u,t) où la
# solution optimale attend réellement : l'écart dit si la feature porte du signal.
function wait_feature_stats(contexts)
    nfw = length(WAIT_FEATURE_NAMES)
    sum_all, sum_w = zeros(nfw), zeros(nfw)
    mins, maxs = fill(Inf, nfw), fill(-Inf, nfw)
    n_all = n_w = 0
    for ctx in contexts
        for a in eachindex(ctx.xs)
            X = ctx.xs[a].x_wait
            mask = wait_block(ctx.ys[a], ctx.instances[a])
            n_all += size(X, 1)
            for j in 1:nfw
                col = @view X[:, j]
                sum_all[j] += sum(col)
                mins[j] = min(mins[j], minimum(col))
                maxs[j] = max(maxs[j], maximum(col))
            end
            for r in eachindex(mask)
                mask[r] == 0 && continue
                n_w += 1
                for j in 1:nfw
                    sum_w[j] += X[r, j]
                end
            end
        end
    end
    return (; sum_all, sum_w, mins, maxs, n_all, n_w, nfw)
end

function print_wait_feature_stats(contexts)
    st = wait_feature_stats(contexts)
    println(
        "\n[features] coordonnées (u,t) : $(st.n_all), dont $(st.n_w) vraies attentes ",
        "($(round(100 * st.n_w / st.n_all; digits=4))%)",
    )
    println(
        "  ", rpad("feature", 12), lpad("min", 8), lpad("moy", 9), lpad("max", 8),
        "  |", lpad("moy sur attentes", 18), lpad("écart", 9),
    )
    for j in 1:st.nfw
        m_all = st.sum_all[j] / st.n_all
        m_w = st.n_w == 0 ? NaN : st.sum_w[j] / st.n_w
        println(
            "  ", rpad(WAIT_FEATURE_NAMES[j], 12),
            lpad(round(st.mins[j]; digits=3), 8),
            lpad(round(m_all; digits=3), 9),
            lpad(round(st.maxs[j]; digits=3), 8),
            "  |", lpad(round(m_w; digits=3), 18),
            lpad(round(m_w - m_all; digits=3), 9),
        )
    end
    return nothing
end

# --- Modèle ------------------------------------------------------------------

# Vérifications structurelles avant tout entraînement. Elles doivent porter sur
# un agent NON dégénéré : si son départ est adjacent à son arrivée, ŷ == y_true
# dès l'initialisation et tous les gradients sont nuls, ce qui ne teste rien.
function check_model(model, data)
    a = findfirst(
        a -> sum(wait_block(data.y[a], data.instances[a])) > 0, eachindex(data.y)
    )
    x, y, inst = data.x[a], data.y[a], data.instances[a]
    θ = model(x)
    lay = inst.layout
    woff = lay.T * lay.Emove

    (; η) = heads(model, x)
    θ_edge = heads(model, x).θ
    move_ok = θ[1:woff] ≈ repeat(θ_edge[lay.move_row], lay.T)
    wait_ok = θ[(woff + 1):end] ≈ repeat(θ_edge[lay.loop_row], lay.T) .+ η

    # seed fixe : le gradient et E[ŷ] doivent être calculés sur le MÊME tirage
    # pour que l'identité de Fenchel-Young soit vérifiable exactement.
    _, perturbed = make_loss(; seed=0)
    lossd = FenchelYoungLoss(perturbed)
    g = only(Flux.gradient(t -> lossd(t, y; instance=inst), θ))
    ŷ_exp = perturbed(θ; instance=inst)
    _, grads = Flux.withgradient(m -> lossd(m(x), y; instance=inst), model)
    norm2(gr) = sqrt(sum(sum(abs2, p) for p in Flux.trainables(gr); init=0.0))
    gθ = norm2((grads[1].edge_net, grads[1].agent_net_θ, grads[1].combine_θ))
    gη = norm2((grads[1].wait_net, grads[1].agent_net_η, grads[1].combine_η))

    println("\n[modèle] paramètres : $(sum(length, Flux.trainables(model)))   ",
            "|θ| = $(length(θ)) (attendu $(lay.n))")
    println("         bloc move == repeat(θ_move, T) : $move_ok   ",
            "bloc wait == repeat(θ_wait, T) .+ η : $wait_ok")
    println("         η ≡ 0 à l'init : $(all(iszero, η))   θ ≤ 0 partout : $(all(<=(0), θ))")
    println("         agent de test #$a (dep=$(inst.dep), arr=$(inst.arr)) : ",
            "cible = $(Int(sum(move_block(y, inst)))) mouvements + ",
            "$(Int(sum(wait_block(y, inst)))) attente(s)")
    println("         loss(θ, y_true) = $(round(lossd(θ, y; instance=inst); digits=4))   ",
            "loss(θ, ŷ(θ)) = ",
            "$(round(lossd(θ, temporal_shortest_path(θ; instance=inst); instance=inst); digits=4))")
    println("         identité Fenchel-Young : max |∇θ L - (E[ŷ] - y)| = ",
            "$(maximum(abs, g - (ŷ_exp - y)))")
    println("         Σ ∇θ sur le bloc wait = $(round(sum(@view g[(woff + 1):end]); digits=4)) ",
            "= prédites ($(round(sum(@view ŷ_exp[(woff + 1):end]); digits=3))) ",
            "- vraies ($(Int(sum(wait_block(y, inst)))))")
    println("         ‖∇ tête θ‖ = $(round(gθ; digits=5))   ‖∇ tête η‖ = $(round(gη; digits=5))")
    return a
end

# --- Comportement du maximiseur face aux cibles -------------------------------

function maximizer_diagnostics(model, data)
    nw_pred = nw_true = hits = exact = 0.0
    len_pred = len_true = 0.0
    for (x, y, inst) in zip(data.x, data.y, data.instances)
        ŷ = temporal_shortest_path(model(x); instance=inst)
        wp, wt = wait_block(ŷ, inst), wait_block(y, inst)
        nw_pred += sum(wp)
        nw_true += sum(wt)
        hits += sum(min.(wp, wt))          # attentes prédites au bon (u,t)
        len_pred += sum(ŷ)
        len_true += sum(y)
        exact += (ŷ == y)
    end
    n = length(data.x)
    return (;
        nw_pred=Int(nw_pred), nw_true=Int(nw_true), hits=Int(hits), exact=Int(exact),
        len_pred=len_pred / n, len_true=len_true / n, n,
    )
end

function print_maximizer_diagnostics(label, model, datasets)
    println("\n[maximiseur vs cibles — $label]")
    for (name, data) in datasets
        d = maximizer_diagnostics(model, data)
        println(
            "  $(rpad(name, 6)) : attentes $(d.nw_pred)/$(d.nw_true) ",
            "(bien placées $(d.hits)) | longueur $(round(d.len_pred; digits=2)) ",
            "vs $(round(d.len_true; digits=2)) | cibles reproduites $(d.exact)/$(d.n)",
        )
    end
    return nothing
end

# --- Accuracy -----------------------------------------------------------------
#
# y et ŷ sont des indicateurs 0/1 des arcs du DAG : une coordonnée allumée par
# transition. On mesure donc la reconstruction arc par arc, en micro-moyenne
# (on somme les comptes sur tous les agents avant de faire les ratios) :
#
#   TP = |arcs prédits ∩ arcs vrais|,  P = |arcs prédits|,  R = |arcs vrais|
#   précision = TP/P,  rappel = TP/R,  F1 = 2PR/(P+R)
#
# `arc` porte sur tout le vecteur, `move` et `wait` sur chacun des deux blocs.
# Le rappel du bloc wait est LA métrique de l'extension temporelle : c'est la
# fraction des attentes de la solution optimale que le modèle retrouve, au bon
# sommet ET à la bonne date. `exact` est la fraction d'agents dont le chemin
# temporel est reproduit intégralement.
function accuracy_metrics(model, data)
    tp = zeros(Int, 3)   # arc, move, wait
    np = zeros(Int, 3)
    nt = zeros(Int, 3)
    exact = 0
    for (x, y, inst) in zip(data.x, data.y, data.instances)
        ŷ = temporal_shortest_path(model(x); instance=inst)
        blocks = ((ŷ, y), (move_block(ŷ, inst), move_block(y, inst)),
                  (wait_block(ŷ, inst), wait_block(y, inst)))
        for (i, (p, t)) in enumerate(blocks)
            tp[i] += Int(sum(min.(p, t)))
            np[i] += Int(sum(p))
            nt[i] += Int(sum(t))
        end
        exact += (ŷ == y)
    end
    ratio(a, b) = b == 0 ? NaN : a / b
    return (;
        names=("arc", "move", "wait"),
        precision=[ratio(tp[i], np[i]) for i in 1:3],
        recall=[ratio(tp[i], nt[i]) for i in 1:3],
        f1=[ratio(2 * tp[i], np[i] + nt[i]) for i in 1:3],
        tp, np, nt,
        exact=exact / length(data.x),
        n=length(data.x),
    )
end

pct(v) = isnan(v) ? "   n/a" : lpad(string(round(100 * v; digits=1)), 6)

function print_accuracy(models, datasets)
    println("\n[accuracy] reconstruction arc par arc du chemin temporel (micro-moyenne)")
    println(
        "  ", rpad("modèle", 10), rpad("jeu", 7),
        lpad("arc P", 7), lpad("arc R", 7), lpad("arc F1", 7), "  ",
        lpad("move F1", 8), "  ", lpad("wait P", 7), lpad("wait R", 7), lpad("wait F1", 8),
        "  ", lpad("exact", 7), lpad("waits", 10),
    )
    for (label, model) in models
        for (name, data) in datasets
            m = accuracy_metrics(model, data)
            println(
                "  ", rpad(label, 10), rpad(name, 7),
                pct(m.precision[1]), pct(m.recall[1]), pct(m.f1[1]), "  ",
                lpad(pct(m.f1[2]), 8), "  ",
                pct(m.precision[3]), pct(m.recall[3]), lpad(pct(m.f1[3]), 8), "  ",
                pct(m.exact), lpad("$(m.tp[3])/$(m.nt[3])", 10),
            )
        end
    end
    return nothing
end

# --- Où en est η ? ------------------------------------------------------------
#
# Pour que le DP produise une attente en (u,t), il faut que son coût
#   coût_wait(u,t) = -(θ_wait(u) + η(u,t))
# devienne strictement NÉGATIF. On regarde donc le coût d'attente aux (u,t) où
# la cible attend vraiment, et le coût minimal atteignable par agent.
function eta_stats(model, data)
    lo, hi, s, n = Inf, -Inf, 0.0, 0
    cost_at_true, cost_min = Float64[], Float64[]
    for (x, y, inst) in zip(data.x, data.y, data.instances)
        (; θ, η) = heads(model, x)
        θw = θ[inst.layout.loop_row]
        lo, hi = min(lo, minimum(η)), max(hi, maximum(η))
        s += sum(η)
        n += length(η)
        costs = [-(θw[mod1(r, inst.layout.V)] + η[r]) for r in eachindex(η)]
        push!(cost_min, minimum(costs))
        wb = wait_block(y, inst)
        for r in eachindex(wb)
            wb[r] == 0 && continue
            push!(cost_at_true, costs[r])
        end
    end
    return (; lo, hi, moy=s / n, cost_at_true, cost_min)
end

function print_eta_stats(model_init, model_final, data)
    println("\n[η]  (le coût d'attente doit passer < 0 pour que le DP attende)")
    for (label, m) in ("init" => model_init, "après" => model_final)
        es = eta_stats(m, data)
        println(
            "  $(rpad(label, 6)) η : min=$(round(es.lo; digits=3)) ",
            "moy=$(round(es.moy; digits=3)) max=$(round(es.hi; digits=3))",
        )
        println(
            "          coût aux vrais (u,t) : min=$(round(minimum(es.cost_at_true); digits=3)) ",
            "moy=$(round(mean(es.cost_at_true); digits=3)) ",
            "max=$(round(maximum(es.cost_at_true); digits=3))",
        )
        println(
            "          coût minimal par agent : moy=$(round(mean(es.cost_min); digits=3)), ",
            "agents avec un coût < 0 : $(count(<(0), es.cost_min))/$(length(es.cost_min))",
        )
    end
    return nothing
end

# --- Résolution complète : comparaison des modèles ----------------------------
#
# Le maximiseur ne planifie qu'un agent à la fois, sans les autres. La vraie
# métrique est le coût de la solution JOINTE produite par le planning
# prioritaire, évalué avec les VRAIS poids du graphe (θ n'est qu'un moyen
# d'orienter les chemins). On la compare à l'optimal du benchmark, et aux deux
# références du package : cooperative A* et Dijkstra indépendant.
function evaluate_solutions(model, contexts; seed::Int=0, conflict_factor::Float64=1.0)
    rng = MersenneTwister(seed)
    return map(contexts) do ctx
        mapf = ctx.mapf
        sol_ref = Solution(ctx.scen)
        optimal = sum_of_costs(sol_ref, mapf)
        order = randperm(rng, length(mapf.departures))
        θs = [model(x) for x in ctx.xs]
        sol = prioritized_planning(mapf, θs, ctx.layout, order; conflict_factor)
        return (;
            feasible=is_feasible(sol, mapf),
            gap=(sum_of_costs(sol, mapf) - optimal) / optimal,
            conflicts=sum_of_conflicts(sol, mapf),
            waits=sum(nb_waits.(sol.paths)),
            ref_waits=sum(nb_waits.(sol_ref.paths)),
            sol,
        )
    end
end

# Référence : cooperative A*. Dijkstra indépendant est écarté — ses chemins
# ignorent les conflits, donc son gap est négatif et sa faisabilité nulle : il
# ne compare rien.
function baseline_rows(contexts; seed::Int=0, conflict_factor::Float64=1.0)
    rng = MersenneTwister(seed)
    return map(contexts) do ctx
        mapf = ctx.mapf
        optimal = sum_of_costs(Solution(ctx.scen), mapf)
        order = randperm(rng, length(mapf.departures))
        # Même traitement des conflits que le planning prioritaire du DFL : sans
        # prix de conflit, cooperative A* échoue sur les instances denses.
        price = conflict_factor * nv(mapf.graph) * maximum(mapf.graph.weights)
        sol = cooperative_astar(mapf, order; conflict_price=price)
        return (;
            feasible=is_feasible(sol, mapf),
            gap=(sum_of_costs(sol, mapf) - optimal) / optimal,
            conflicts=sum_of_conflicts(sol, mapf),
            waits=sum(nb_waits.(sol.paths)),
        )
    end
end

function print_rows(label, rows)
    f = mean(getfield.(rows, :feasible))
    gaps = getfield.(rows, :gap)
    println(
        "  $(rpad(label, 18)) faisable=$(lpad(round(100f; digits=1), 5))%  ",
        "gap moyen=$(lpad(round(100 * mean(gaps); digits=2), 6))%  ",
        "gap max=$(lpad(round(100 * maximum(gaps); digits=2), 6))%  ",
        "conflits=$(lpad(sum(getfield.(rows, :conflicts)), 4))  ",
        "attentes=$(lpad(sum(getfield.(rows, :waits)), 4))",
    )
    return nothing
end

# Renvoie les séries de gaps, prêtes pour le boxplot.
function compare_solutions(models, contexts, name; seed::Int=0)
    println("\n[solution jointe — $name ($(length(contexts)) instances)]")
    series = Pair{String,Vector{Float64}}[]
    for (label, model) in models
        rows = evaluate_solutions(model, contexts; seed)
        print_rows("DFL $label", rows)
        push!(series, "DFL $label" => collect(getfield.(rows, :gap)))
    end
    coop = baseline_rows(contexts; seed)
    print_rows("Cooperative A*", coop)
    push!(series, "Coop A*" => collect(getfield.(coop, :gap)))
    ref_waits = sum(sum(nb_waits.(Solution(ctx.scen).paths)) for ctx in contexts)
    println("  optimal du benchmark : gap=0%, attentes=$ref_waits")
    return series
end

# Boxplot des gaps, sans dépendre de StatsPlots : boîte Q1-Q3, médiane,
# moustaches à 1.5·IQR, points au-delà.
function gap_boxplot(series, path; title::String="")
    n = length(series)
    plt = plot(;
        legend=false, ylabel="gap vs optimal (%)", title,
        xticks=(1:n, first.(series)), xlims=(0.4, n + 0.6), grid=:y,
    )
    for (i, (_, gaps)) in enumerate(series)
        g = sort(100 .* gaps)
        q1, med, q3 = quantile(g, 0.25), quantile(g, 0.5), quantile(g, 0.75)
        iqr = q3 - q1
        lo = minimum(filter(>=(q1 - 1.5iqr), g))
        hi = maximum(filter(<=(q3 + 1.5iqr), g))
        w = 0.28
        plot!(plt, Shape([i - w, i + w, i + w, i - w], [q1, q1, q3, q3]);
              fillcolor=i, fillalpha=0.35, linecolor=:black)
        plot!(plt, [i - w, i + w], [med, med]; color=:black, lw=2)
        plot!(plt, [i, i], [q3, hi]; color=:black)
        plot!(plt, [i, i], [lo, q1]; color=:black)
        plot!(plt, [i - w / 2, i + w / 2], [hi, hi]; color=:black)
        plot!(plt, [i - w / 2, i + w / 2], [lo, lo]; color=:black)
        out = filter(x -> x < lo || x > hi, g)
        isempty(out) || scatter!(plt, fill(i, length(out)), out; color=:black, ms=3)
    end
    savefig(plt, path)
    return path
end

# --- Test isolé ---------------------------------------------------------------
#
# On surentraîne le modèle sur UN agent dont la cible attend. S'il n'y arrive
# pas, le problème est dans le mécanisme (signe, plomberie, capacité). S'il y
# arrive alors que l'entraînement complet échoue, le problème est la dilution :
# la grande majorité des agents ne donne aucun gradient à la tête η.
function isolated_overfit(model, data, a; steps::Int=300, lr::Float64=1e-2, every::Int=50)
    x, y, inst = data.x[a], data.y[a], data.instances[a]
    V = inst.layout.V
    r_true = findfirst(>(0), wait_block(y, inst))
    u_true, t_true = mod1(r_true, V), div(r_true - 1, V) + 1
    loss, _ = make_loss()
    m = deepcopy(model)
    opt_state = Flux.setup(Flux.Adam(lr), m)
    println("\n[test isolé sur l'agent #$a] cible : attente en (u=$u_true, t=$t_true), ",
            "chemin $(path_from_y(y, inst.layout, inst.dep))")
    for step in 0:steps
        if step % every == 0
            θ = m(x)
            (; η) = heads(m, x)
            θw = heads(m, x).θ[inst.layout.loop_row]
            costs = [-(θw[mod1(r, V)] + η[r]) for r in eachindex(η)]
            println(
                "  step $(lpad(step, 3)) : loss=$(round(loss(θ, y; instance=inst); digits=4)) ",
                "| coût wait au vrai (u,t) = $(round(costs[r_true]; digits=4)) ",
                "| coût wait min = $(round(minimum(costs); digits=4)) ",
                "| chemin = $(temporal_dp_path(θ, inst))",
            )
        end
        _, gr = Flux.withgradient(mm -> loss(mm(x), y; instance=inst), m)
        Flux.update!(opt_state, m, gr[1])
    end
    return m
end
