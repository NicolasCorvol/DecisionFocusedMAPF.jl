module DecisionFocusedMAPF

using MultiAgentPathFinding
using InferOpt
using Flux
using Graphs
using SimpleWeightedGraphs
using SparseArrays
using Statistics
using Random
using ProgressMeter
using HTTP
using JSON
using CSV
using DataFrames
using DataDeps: DataDeps, @datadep_str, register, ManualDataDep

include("import_solutions.jl")

export import_solutions, link_to_datadeps, instance_dir
export register_solution_datadep, register_imported_solutions

__init__() = (register_imported_solutions(); nothing)

end
