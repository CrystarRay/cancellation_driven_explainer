# Objective-alignment control

Added before reading external selected-subset evaluation outcomes. Run the
same navigator, official MCTS, 100 rollouts, c_puct10, panels and native replay
with reward=-KL(original||retained). Keep the original signed-logit reward
results separately. This is a diagnostic adaptation of TGNNExplainer, not its
original reward. The search still queries native subsets and pays for them;
it cannot access the exhaustive evaluation table. No tuning of rollout count
or selection after metrics. Include both in every final table.
