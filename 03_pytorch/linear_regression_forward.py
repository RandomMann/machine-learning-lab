import numpy as np
import torch

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")

data = torch.tensor(data, dtype=torch.float32)
X = data[:, 0:5]
y = data[:, 5:6]
w = torch.zeros(5, 1)
b = torch.zeros(1, 1)

y_pred = X @ w + b
loss = (y - y_pred) ** 2
loss = torch.mean(loss)

print(X.shape)
print(y.shape)
print(y_pred.shape)
print(loss.shape)
print(loss)
