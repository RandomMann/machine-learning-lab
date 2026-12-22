import numpy as np
import torch

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
data = torch.tensor(data, dtype=torch.float32)

X = data[:, 0:5]
y = data[:, 5:6]

X_mean = torch.mean(X, dim=0, keepdim=True)
X_std = torch.std(X, dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

criterion = torch.nn.MSELoss()
activation = torch.nn.ReLU()

linear_1 = torch.nn.Linear(5, 8)
linear_2 = torch.nn.Linear(8, 1)

Z = linear_1(X_norm)
H = activation(Z)
y_pred = linear_2(H)

loss = criterion(y_pred, y)

N = X_norm.shape[0]
lr = 0.01

# Manual backpropagation
error = y_pred - y
delta_2 = (2 * error) / N

dW2 = delta_2.T @ H
db2 = torch.sum(delta_2, dim=0)

# Check dimensions
print("error shape:", error.shape)
print("delta_2 shape:", delta_2.shape)
print("dW2 shape:", dW2.shape)
print("db2 shape:", db2.shape)

# Backpropagate through the output layer
dH = ...

# Calculate the derivative of ReLU
relu_grad = ...

# Backpropagate through ReLU
delta_1 = ...

print("dH shape:", dH.shape)
print("relu_grad shape:", relu_grad.shape)
print("delta_1 shape:", delta_1.shape)
