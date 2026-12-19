import matplotlib.pyplot as plt
import numpy as np
import torch

# Load the dataset
data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
data = torch.tensor(data, dtype=torch.float32)

# Extract features and target values
X = data[:, 0:5]
y = data[:, 5:6]

# Standardize input features
X_mean = torch.mean(X, dim=0, keepdim=True)
X_std = torch.std(X, dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

# Initialize model parameters
w = torch.zeros(5, 1, requires_grad=True)
b = torch.zeros(1, 1, requires_grad=True)

# Set the learning rate
lr = 0.01

loss_history = []

# Training loop
for epoch in range(1000):
    # 1. Forward pass
    y_pred = X_norm @ w + b

    # 2. Compute the mean squared error
    loss = (y - y_pred) ** 2
    loss = torch.mean(loss)
    loss_history.append(loss.item())

    if epoch % 100 == 0:
        print(f"for {epoch} round, loss is {loss_history[epoch]}")

    # 4. Backward propagation
    loss.backward()

    # 5. Update parameters without tracking gradients
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # 6. Reset gradients
    w.grad.zero_()
    b.grad.zero_()


# Compute the final loss after the last parameter update
with torch.no_grad():
    y_pred = X_norm @ w + b
    loss = (y - y_pred) ** 2
    loss = torch.mean(loss)

# Print the final loss
print(w, b)

plt.plot(loss_history)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("loss_function_change")
plt.yscale("log")
plt.grid(True)
plt.show()
