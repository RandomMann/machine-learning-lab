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

model = torch.nn.Linear(5, 1)
lr = 0.01
loss_history = []
optimizer = torch.optim.SGD(model.parameters(), lr=lr)
criterion = torch.nn.MSELoss()

# Training loop
for epoch in range(500):
    # 1. Forward pass
    y_pred = model(X_norm)

    # 2. Compute the mean squared error
    loss = criterion(y_pred, y)
    loss_history.append(loss.item())

    if epoch % 50 == 0:
        print(f"for {epoch} round, loss is {loss_history[epoch]}")

    # 4. Backward propagation
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()


# Compute the final loss after the last parameter update
with torch.no_grad():
    y_pred = model(X_norm)
    loss = criterion(y_pred, y)
# Print the final loss
print(model.weight, model.bias)
print(loss.item())
print(model.weight.shape)
print(model.bias.shape)

plt.plot(loss_history)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("loss_function_change")
plt.yscale("log")
plt.grid(True)
plt.show()
