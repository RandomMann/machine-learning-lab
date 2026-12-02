def get_final_losses(experiments):
    final_val_loss = {}

    for name, value in experiments.items():
        final_val_loss[name] = value["val_loss"][-1]

    return final_val_loss

def find_best_model(experiments):
    final_val_loss = float("inf")
    best_model = None
    final_val_loss_models = get_final_losses(experiments)
    
    for name, value in final_val_loss_models.items():
        if value < final_val_loss:
            final_val_loss = value
            best_model = name

    return best_model, final_val_loss

def calculate_generalization_gaps(experiments):
    gaps = {}
    final_val_losses = get_final_losses(experiments)

    for name, value in experiments.items():
        final_train_loss = value["train_loss"][-1]
        gaps[name] = final_val_losses[name] - final_train_loss

    return gaps

def find_best_epochs(experiments):
    results = {}

    for name, loss in experiments.items():
        val_losses = loss["val_loss"]

        min_loss = min(val_losses)
        best_epoch = val_losses.index(min_loss) + 1

        results[name] = (best_epoch, min_loss)

    return results



