from torch.utils.data import TensorDataset, DataLoader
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

dataset = TensorDataset(X_norm, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
total_samples = 0
total_batches = 0

print(dataset[0])

for index, (X_batch, y_batch) in enumerate(dataloader):
    total_batches += 1
    total_samples = total_samples + X_batch.shape[0]
    print(index, X_batch.shape, y_batch.shape, total_samples)
    
print(total_batches)
print(total_samples)


