from analysis import calculate_generalization_gaps
from analysis import find_best_epochs

experiments = {
    "model_A": {
        "train_loss": [0.95, 0.62, 0.35, 0.18],
        "val_loss": [0.98, 0.65, 0.42, 0.45]
    },
    "model_B": {
        "train_loss": [0.92, 0.58, 0.32, 0.21],
        "val_loss": [0.95, 0.61, 0.38, 0.29]
    },
    "model_C": {
        "train_loss": [0.91, 0.55, 0.25, 0.10],
        "val_loss": [0.94, 0.60, 0.45, 0.58]
    }
}


gaps = calculate_generalization_gaps(experiments)

for name, gap in gaps.items():
    print(f"{name}: {gap:.2f}")


    from analysis import find_best_epochs

best_epochs = find_best_epochs(experiments)

for name, (epoch, loss) in best_epochs.items():
    print(f"{name}: Epoch {epoch}, Loss {loss:.2f}")