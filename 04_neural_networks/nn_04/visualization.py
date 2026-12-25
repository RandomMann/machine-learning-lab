import matplotlib.pyplot as plt


def plot_loss(loss_history):

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.title("Neural Network Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
