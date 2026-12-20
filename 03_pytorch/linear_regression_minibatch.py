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

data_set = TensorDataset(X_norm, y)
data_load = DataLoader(data_set, batch_size=32, shuffle=True)

model = torch.nn.Linear(5, 1, bias=True)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
)

total_samples = 0
criterion = torch.nn.MSELoss()
loss_history = []

for epoch in range(500):
    epoch_loss = 0.0
    total_samples = 0
    for X_batch, y_batch in data_load:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

print(model.weight, model.bias)
