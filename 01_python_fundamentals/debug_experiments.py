experiments = {
    "model_A": [0.8, 0.5, 0.3],
    "model_B": [0.9, 0.4, 0.2],
    "model_C": [0.7, 0.6, 0.5]
}

results = {}
loss_improvements = {}

#below_average_models = []
best_loss = float("inf")
most_improved_loss = float("-inf")
best_model = None
most_improved_model = None

for name, losses in experiments.items():
    final_loss = losses[-1]
    results[name] = final_loss
    loss_improvement = losses[0] - final_loss
    loss_improvements[name] = loss_improvement

    if final_loss < best_loss:
        best_loss = final_loss
        best_model = name

average_loss = sum(results.values()) / len(results)

for name, losse in loss_improvements.items():
    if losse > most_improved_loss:
        most_improved_loss = losse
        most_improved_model = name

below_average_models = [name for name, value in results.items() if value < average_loss]

print(below_average_models)
print(results)
print(best_model)
print(best_loss)
print(average_loss)
print(loss_improvements)
print(most_improved_model)