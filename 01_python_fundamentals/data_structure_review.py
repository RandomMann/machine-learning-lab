models = {
    "model_A": {
        "accuracy": 0.85,
        "predictions": [0, 1, 2, 1, 0]
    },
    "model_B": {
        "accuracy": 0.92,
        "predictions": [1, 1, 2, 2, 0]
    },
    "model_C": {
        "accuracy": 0.78,
        "predictions": [0, 0, 1, 1, 0]
    }
}

accuracies = {}
unique_predictions = {}
best_model = None
best_accuracy = float("-inf")

for name, config in models.items():
	accuracies[name] = config["accuracy"]
	unique_predictions[name] = set(config["predictions"])
	if config["accuracy"] > best_accuracy:
		best_accuracy = config["accuracy"]
		best_model = name


average_accuracy = sum(accuracies.values()) / len(accuracies)
above_average_models = [name for name, value in accuracies.items() if value > average_accuracy]

print(accuracies)
print(average_accuracy)
print(best_accuracy)
print(best_model)
print(above_average_models)
print(unique_predictions)