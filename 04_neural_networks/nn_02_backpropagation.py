import numpy as np
import torch

# Load dataset
data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
data = torch.tensor(data, dtype=torch.float32)

X = data[:, 0:5]
y = data[:, 5:6]

# Standardize input features
X_mean = torch.mean(X, dim=0, keepdim=True)
X_std = torch.std(X, dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

# Define the neural network
criterion = torch.nn.MSELoss()
activation = torch.nn.ReLU()

linear_1 = torch.nn.Linear(5, 8)
linear_2 = torch.nn.Linear(8, 1)

# Forward propagation
linear_1_output = linear_1(X_norm)
relu_output = activation(linear_1_output)
y_pred = linear_2(relu_output)

loss = criterion(y_pred, y)

N = X_norm.shape[0]
lr = 0.01

# Manual backpropagation

# Step 1: Gradient of loss with respect to predictions
error = y_pred - y
grad_pred = (2 * error) / N

# Step 2: Gradients of Linear 2 parameters
grad_weight_2 = grad_pred.T @ relu_output
grad_bias_2 = torch.sum(grad_pred, dim=0)

# Step 3: Gradient of loss with respect to ReLU output
grad_relu_output = grad_pred @ linear_2.weight

# Step 4: Local derivative of ReLU
relu_derivative = (linear_1_output > 0).float()

# Step 5: Gradient of loss with respect to Linear 1 output
grad_linear_1_output = (
    grad_relu_output * relu_derivative
)  # Element-wise multiplication instead of direct matrix multiplication

# Step 6: Gradients of Linear 1 parameters
grad_weight_1 = grad_linear_1_output.T @ X_norm
grad_bias_1 = torch.sum(grad_linear_1_output, dim=0)

loss.backward()

print("Manual gradient:")
print(grad_weight_1)

print("Autograd gradient:")
print(linear_1.weight.grad)
