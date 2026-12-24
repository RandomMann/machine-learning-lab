import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Load dataset
data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
data = torch.tensor(data, dtype=torch.float32)

X = data[:, 0:5]
y = data[:, 5:6]

# Standardize input features
X_mean = torch.mean(X, dim=0, keepdim=True)
X_std = torch.std(X, dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

# Form a new dataset and separate them into batches
data_set = TensorDataset(X_norm, y)
dataloader = DataLoader(data_set, batch_size=32, shuffle=True)

# Generate a nn
model = torch.nn.Sequential(
    torch.nn.Linear(5, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)
)

criterion = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

# Training loop
epochs = 1000
loss_history = []

for epoch in range(epochs):
    total_loss = 0.0

    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()

        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.shape[0]

    mean_loss = total_loss / len(data_set)
    loss_history.append(mean_loss)

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {mean_loss:.4f}")

# Plot training loss
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), loss_history, label="MLP Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.yscale("log")
plt.title("Neural Network Training")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
