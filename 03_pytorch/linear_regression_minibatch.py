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
    batch_samples = 0
    for X_batch, y_batch in data_load:
        batch_samples = X_batch.shape[0]
        total_samples += batch_samples
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        epoch_loss += loss.item() * batch_samples
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    epoch_loss = epoch_loss / total_samples
    loss_history.append(epoch_loss)
    if epoch % 50 == 0:
        print(epoch, epoch_loss)

# Evaluate the final model
with torch.no_grad():
    y_pred = model(X_norm)
    final_loss = criterion(y_pred, y)

print("Final MSE:", final_loss.item())


# Plot the training loss
plt.figure(figsize=(10, 5))
plt.plot(loss_history, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Mini-batch Gradient Descent")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
