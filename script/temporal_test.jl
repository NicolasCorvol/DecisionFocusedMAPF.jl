using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "temporal_pipeline.jl"))
include(joinpath(@__DIR__, "temporal_diagnostics.jl"))

# =============================================================================
# Test end-to-end
# =============================================================================

train_ctx = build_contexts(make_scens(TRAIN_IDS))
val_ctx = build_contexts(make_scens(VAL_IDS))
test_ctx = build_contexts(make_scens(TEST_IDS, TEST_MAPS))
train, val, test = flatten(train_ctx), flatten(val_ctx), flatten(test_ctx)
datasets = ("train" => train, "val" => val, "test" => test)

lay = train_ctx[1].layout
println("--- Instance : $INSTANCE ---")
println(train_ctx[1].mapf)
println(
    "V=$(lay.V)  E=$(lay.E) ($(lay.V) boucles + $(lay.Emove) mouvements)  T=$(lay.T)  ",
    "|θ| = |y| = $(lay.n) = T·|E|",
)
println(
    "features : x_edge $(size(train.x[1].x_edge))  x_wait $(size(train.x[1].x_wait))  ",
    "z $(length(train.x[1].z))",
)
println(
    "instances train/val/test : ",
    "$(length(train_ctx)) / $(length(val_ctx)) / $(length(test_ctx))",
    "   (type_ids $(TRAIN_IDS)/$(VAL_IDS)/$(TEST_IDS) × ",
    "$(length(AGENT_COUNTS)) tailles : $(collect(AGENT_COUNTS)) agents)",
)
println(
    "échantillons (= agents) train/val/test : ",
    "$(length(train.x)) / $(length(val.x)) / $(length(test.x))",
)

check_layout(train_ctx)
check_encoding(train_ctx[1])
check_maximizer(train_ctx[1])
print_wait_feature_stats(train_ctx)

z_mean, z_std = z_normalization(train)
Random.seed!(0)
model0 = generate_statistical_model(z_mean, z_std)
check_model(model0, train)

println("\n--- Entraînement (epochs=$NB_EPOCHS ε=$EPS nb_samples=$NB_SAMPLES lr=$LR) ---")
println("modèle TEMPOREL (les deux têtes apprennent)")
res_temporal = train_model(model0, train, val)
println("modèle STATIQUE (tête η gelée à 0 : le DP ne peut jamais attendre)")
res_static = train_model(model0, train, val; freeze_eta=true)

models = ("temporel" => res_temporal.best_model, "statique" => res_static.best_model)

print_maximizer_diagnostics("init", model0, datasets)
for (label, m) in models
    print_maximizer_diagnostics(label, m, datasets)
end
print_accuracy(models, datasets)
print_eta_stats(model0, res_temporal.best_model, train)

# Résolution complète : le maximiseur ne donne qu'un chemin par agent, sans
# tenir compte des autres. On mesure ce qui compte vraiment — le coût de la
# solution jointe produite par le planning prioritaire, comparé à l'optimal.
series_test = compare_solutions(models, test_ctx, "Test")
series_train = compare_solutions(models, train_ctx, "Train")

gap_boxplot(
    series_test, joinpath(@__DIR__, "..", "gaps_test_$INSTANCE.png");
    title="Gap vs optimal — test ($(length(test_ctx)) instances)",
)
gap_boxplot(
    series_train, joinpath(@__DIR__, "..", "gaps_train_$INSTANCE.png");
    title="Gap vs optimal — train ($(length(train_ctx)) instances)",
)
println(
    "boxplots : ", normpath(joinpath(@__DIR__, "..", "gaps_test_$INSTANCE.png")), " et ",
    normpath(joinpath(@__DIR__, "..", "gaps_train_$INSTANCE.png")),
)

plt = plot(
    0:NB_EPOCHS, res_temporal.train_losses;
    label="temporel — train", xlabel="epoch", ylabel="Fenchel-Young loss",
    title="Extension temporelle ($INSTANCE, $(first(AGENT_COUNTS))-$(last(AGENT_COUNTS)) agents)",
    linewidth=2,
)
plot!(plt, 0:NB_EPOCHS, res_temporal.val_losses; label="temporel — val", linewidth=2)
plot!(plt, 0:NB_EPOCHS, res_static.train_losses; label="statique — train", linewidth=2, ls=:dash)
plot!(plt, 0:NB_EPOCHS, res_static.val_losses; label="statique — val", linewidth=2, ls=:dash)
plot_path = joinpath(@__DIR__, "..", "losses_temporal_$INSTANCE.png")
savefig(plt, plot_path)
println("\ncourbes : ", normpath(plot_path))
