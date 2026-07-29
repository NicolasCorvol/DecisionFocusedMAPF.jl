# Import des données de benchmark pour une carte
# À lancer une seule fois par carte :
#   julia script/import_benchmark.jl [carte]
# 1. télécharge les meilleires solutions connues dans instances/<carte>/<carte>.csv
# 2. rend ce dossier visible par DataDeps, pour que Solution(scen) marche
# 3. vérifie sur quelques instances que les chemins décodés sont corrects

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using DecisionFocusedMAPF
using MultiAgentPathFinding

instance = length(ARGS) >= 1 ? ARGS[1] : "empty-8-8"

# --- 1 & 2 : import puis mise à disposition ---------------------------------
path = import_solutions(instance)
link = link_to_datadeps(instance)
@info "Solutions disponibles" path link

# --- 3 : validation ----------------------------------------------------------
# Le décodage des plans (chaînes de 'u'/'d'/'l'/'r'/'w') suppose une convention
# d'orientation. On la vérifie plutôt que de lui faire confiance : chaque
# solution doit être sans conflit, et son coût doit valoir le coût annoncé.
@info "Validation sur quelques instances"
for type_id in 1:3, agents in (4, 16, 32)
    scen = BenchmarkScenario(; instance, scen_type="even", type_id, agents)
    try
        mapf = MAPF(scen)
        sol = Solution(scen)
        feasible = is_feasible(sol, mapf)
        cost = sum_of_costs(sol, mapf)
        # Coût annoncé par le tracker, pour vérifier que le décodage est exact.
        announced = MultiAgentPathFinding.read_benchmark_solution(scen).solution_cost
        ok = feasible && cost == announced
        println(
            "even-$type_id, $agents agents : faisable=$feasible, coût=$cost, " *
            "annoncé=$announced $(ok ? "✓" : "✗")",
        )
    catch e
        println("even-$type_id, $agents agents : ÉCHEC — ", sprint(showerror, e))
    end
end
