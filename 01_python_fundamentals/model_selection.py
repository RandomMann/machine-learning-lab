def calculate_average(values):
    average = sum(values) / len(values)
    return average


def select_models(models, avg_threshold=0.5, final_threshold=0.15):
    selected_models = {}
    for name, config in models.items():
        average_loss = calculate_average(config["losses"])
        final_loss = config["losses"][-1]
        if average_loss < avg_threshold and final_loss < final_threshold:
           selected_models[name] = {"average_loss":average_loss, "final_loss":final_loss}
         
    return selected_models


models = {
    "model_A": {
        "losses": [0.8, 0.4, 0.2]
    },
    "model_B": {
        "losses": [0.9, 0.7, 0.5]
    },
    "model_C": {
        "losses": [0.6, 0.3, 0.1]
    }
}


results = select_models(models)

print(results)