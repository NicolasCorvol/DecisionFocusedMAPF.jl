# =============================================================================
# Import des solutions "best known" depuis Tracking Progress in MAPF
#
# Le serveur historique (tracker-legacy.pathfinding.ai), d'où DataDeps télécharge
# les solutions, est HS. Le nouveau tracker expose la même donnée via une API
# JSON en deux appels :
#
#   GET  /scenario        -> tous les scénarios, chacun avec son identifiant
#   POST /bulk/results    -> les instances d'un scénario, avec leur solution
#
# On rejoue ces appels et on écrit un CSV ayant exactement les colonnes attendues
# par `MultiAgentPathFinding.read_benchmark_solution`.
#
# Les fichiers vont dans `instances/<carte>/` à la racine du projet. Comme
# `Solution(scen)` passe par DataDeps, `link_to_datadeps` crée ensuite un lien
# symbolique depuis le cache DataDeps vers ce dossier.
# =============================================================================

const TRACKER_API = "https://fe2410d1.pathfinding.ai/api"

# Les six colonnes lues par read_benchmark_solution. `solution_plan` est la
# seule qui nous intéresse vraiment : c'est la cible supervisée y.
const SOLUTION_COLUMNS = [
    "scen_type", "type_id", "agents", "lower_cost", "solution_cost", "solution_plan"
]

"""
    instance_dir(instance)

Dossier local où sont rangés les fichiers de la carte `instance`,
c'est-à-dire `<racine du projet>/instances/<instance>/`.
"""
function instance_dir(instance::AbstractString)
    directory = joinpath(pkgdir(DecisionFocusedMAPF), "instances", instance)
    mkpath(directory)
    return directory
end

"""
    tracker_scenarios(instance)

Liste les scénarios du tracker portant sur la carte `instance` (ex. "empty-8-8").

Chaque scénario est un dictionnaire contenant notamment `"id"` (l'identifiant à
passer à [`tracker_results`](@ref)), `"scen_type"` et `"type_id"`.
"""
function tracker_scenarios(instance::AbstractString)
    response = HTTP.get("$TRACKER_API/scenario")
    all_scenarios = JSON.parse(String(response.body))
    scenarios = filter(s -> s["map_name"] == instance, all_scenarios)
    isempty(scenarios) && error("Aucun scénario trouvé pour la carte $instance")
    return scenarios
end

"""
    tracker_results(scenario_id; page_size=500)

Récupère toutes les instances d'un scénario, solutions incluses.

L'API pagine les résultats, on boucle donc jusqu'à recevoir une page incomplète.
"""
function tracker_results(scenario_id::AbstractString; page_size::Int=500)
    results = Dict{String,Any}[]
    skip = 0
    while true
        request = Dict(
            "scenario" => scenario_id,
            "solutions" => true,      # sans ça, pas de solution_plan
            "limit" => page_size,
            "skip" => skip,
        )
        response = HTTP.post(
            "$TRACKER_API/bulk/results",
            ["Content-Type" => "application/json"],
            JSON.json(request),
        )
        page = JSON.parse(String(response.body))
        append!(results, page)
        length(page) < page_size && break   # dernière page
        skip += page_size
    end
    return results
end

# JSON.parse rend `nothing` pour un null, alors que DataFrames/CSV veulent `missing`.
_column(records, key) = [something(get(r, key, missing), missing) for r in records]

"""
    expand_plan(plan)

Décompresse un plan encodé en run-length : un nombre précédant un mouvement
indique combien de fois le répéter.

Le parser de MultiAgentPathFinding lit les plans caractère par caractère et
ignore les chiffres, il lui faut donc la forme développée.

```julia
expand_plan("2rdr2d2r")  # "rrdrddrr"
```
"""
function expand_plan(plan::AbstractString)
    expanded = IOBuffer()
    repeats = 0
    for c in plan
        if isdigit(c)
            repeats = 10 * repeats + (c - '0')
        else
            write(expanded, repeat(c, max(repeats, 1)))
            repeats = 0
        end
    end
    return String(take!(expanded))
end

# Un plan contient une ligne par agent : on décompresse chaque ligne.
expand_plans(plan::AbstractString) = join(map(expand_plan, split(plan, "\n")), "\n")
expand_plans(::Missing) = missing

"""
    import_solutions(instance="empty-8-8"; verbose=true)

Télécharge toutes les solutions connues pour la carte `instance` et les écrit
dans `instances/<instance>/<instance>.csv`. Renvoie le chemin du fichier.
"""
function import_solutions(instance::AbstractString="empty-8-8"; verbose::Bool=true)
    scenarios = tracker_scenarios(instance)
    verbose && @info "Scénarios à récupérer" instance n = length(scenarios)

    records = Dict{String,Any}[]
    for (k, scenario) in enumerate(scenarios)
        append!(records, tracker_results(scenario["id"]))
        verbose &&
            @info "[$k/$(length(scenarios))] $(scenario["scen_type"])-$(scenario["type_id"])" total = length(
                records
            )
    end

    table = DataFrame()
    for name in SOLUTION_COLUMNS
        table[!, name] = _column(records, name)
    end
    # Les plans arrivent compressés en run-length, le parser du package les veut
    # développés.
    table.solution_plan = expand_plans.(table.solution_plan)
    sort!(table, ["scen_type", "type_id", "agents"])

    path = joinpath(instance_dir(instance), "$instance.csv")
    CSV.write(path, table)
    verbose && @info "CSV écrit" path instances = nrow(table) taille_Mo = round(
        filesize(path) / 1e6; digits=2
    )
    return path
end

"""
    link_to_datadeps(instance="empty-8-8")

Rend le dossier `instances/<instance>/` visible par DataDeps, pour que
`MultiAgentPathFinding.Solution(scen)` trouve le CSV importé.

Concrètement, crée un lien symbolique `<cache DataDeps>/mapf-sol-<instance>`
pointant vers notre dossier local.
"""
function link_to_datadeps(instance::AbstractString="empty-8-8")
    root = datadeps_root()
    isnothing(root) && (root = dirname(datadep"mapf-map"))
    link = joinpath(root, "mapf-sol-$instance")
    # `ispath` est faux sur un lien symbolique cassé, d'où le `islink`. Le
    # `force` couvre aussi le vrai dossier laissé par un téléchargement raté.
    (islink(link) || ispath(link)) && rm(link; recursive=true, force=true)
    symlink(instance_dir(instance), link; dir_target=true)
    register_solution_datadep(instance)
    return link
end

"""
    datadeps_root()

Racine du cache DataDeps, trouvée sans rien déclencher : on cherche le dossier
qui contient déjà `mapf-map`. Renvoie `nothing` si aucun ne convient.

Passer par `datadep"mapf-map"` déclencherait un téléchargement si la carte
n'était pas là, ce qu'on ne veut pas faire depuis un `__init__`.
"""
function datadeps_root()
    for dir in DataDeps.standard_loadpath
        isdir(joinpath(dir, "mapf-map")) && return dir
    end
    return nothing
end

"""
    register_solution_datadep(instance)

Déclare auprès de DataDeps le dépôt `mapf-sol-<instance>` correspondant aux
solutions importées localement.

MultiAgentPathFinding n'enregistre un `mapf-sol-<carte>` que pour une liste de
cartes écrite en dur dans son `src/init.jl`, et pointant vers un serveur qui
n'existe plus. Pour toute autre carte, `@datadep_str` lève un `KeyError` avant
même de regarder le lien symbolique créé par [`link_to_datadeps`](@ref). On
enregistre donc un `ManualDataDep`, qui ne télécharge rien et se contente de
résoudre vers les données déjà présentes.

Ne fait rien si le nom est déjà enregistré (cas des cartes de la liste en dur).
"""
function register_solution_datadep(instance::AbstractString)
    name = "mapf-sol-$instance"
    # On ÉCRASE systématiquement l'entrée éventuelle de MultiAgentPathFinding.
    # Pour les cartes de sa liste en dur (src/init.jl, dont maze-32-32-4,
    # room-32-32-4, random-32-32-20), elle pointe vers
    # tracker-legacy.pathfinding.ai qui ne répond plus : il renvoie 157 octets
    # d'erreur au lieu du zip, `unpack` échoue, et DataDeps repose sa question
    # de téléchargement en boucle. Un ManualDataDep ne télécharge rien et se
    # contente de résoudre vers les données locales.
    #
    # Le `delete!` évite l'avertissement « Over-writing registration ».
    haskey(DataDeps.registry, name) && delete!(DataDeps.registry, name)
    register(
        ManualDataDep(
            name,
            """
            Meilleures solutions connues pour la carte $instance, importées
            depuis le tracker par `import_solutions("$instance")` et rangées
            dans `instances/$instance/`.

            Si ce message apparaît, relancer :
                julia --project=. script/import_benchmark.jl $instance
            """,
        ),
    )
    return name
end

"""
    register_imported_solutions()

Enregistre auprès de DataDeps toutes les cartes déjà importées dans
`instances/`. Appelée au chargement du module, pour que `Solution(scen)`
fonctionne dans une nouvelle session sans avoir à relancer l'import.
"""
function register_imported_solutions()
    local_root = joinpath(pkgdir(DecisionFocusedMAPF), "instances")
    isdir(local_root) || return String[]
    cache = datadeps_root()
    names = String[]
    for instance in readdir(local_root)
        isdir(joinpath(local_root, instance)) || continue
        register_solution_datadep(instance)
        # Répare le lien symbolique s'il manque, s'il est cassé, ou s'il a été
        # remplacé par un dossier issu d'un téléchargement raté.
        if !isnothing(cache)
            link = joinpath(cache, "mapf-sol-$instance")
            if !islink(link) || !isdir(link)
                (islink(link) || ispath(link)) && rm(link; recursive=true, force=true)
                symlink(joinpath(local_root, instance), link; dir_target=true)
            end
        end
        push!(names, instance)
    end
    return names
end
