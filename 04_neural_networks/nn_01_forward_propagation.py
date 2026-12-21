import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
data = torch.tensor(data, dtype=torch.float32)

# Extract features and target values
X = data[:, 0:5]
y = data[:, 5:6]
# Standardize input features
X_mean = torch.mean(X, dim=0, keepdim=True)
X_std = torch.std(X, dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

criterion = torch.nn.MSELoss()
activation = torch.nn.ReLU()
linear_1 = torch.nn.Linear(5, 8, bias=True)
linear_2 = torch.nn.Linear(8, 1, bias=True)
Z = linear_1(X_norm)
H = activation(Z)
y_pred = linear_2(H)
loss = criterion(y_pred, y)
