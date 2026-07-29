using DecisionFocusedMAPF
using Documenter

DocMeta.setdocmeta!(DecisionFocusedMAPF, :DocTestSetup, :(using DecisionFocusedMAPF); recursive=true)

makedocs(;
    modules=[DecisionFocusedMAPF],
    authors="Nicolas Corvol <nicolas.corvol@gmail.com> and contributors",
    sitename="DecisionFocusedMAPF.jl",
    format=Documenter.HTML(;
        canonical="https://NicolasCorvol.github.io/DecisionFocusedMAPF.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/NicolasCorvol/DecisionFocusedMAPF.jl",
    devbranch="main",
)
