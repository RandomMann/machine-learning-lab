import torch
from dataset import load_data, standardize
from model import MLP
from torch.utils.data import DataLoader, TensorDataset
from trainer import train
from visualization import plot_loss

X, y = load_data("01_python_fundamentals/data/airfoil_self_noise.dat")
X_norm = standardize(X)

dataset = TensorDataset(X_norm, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

model = MLP()
criterion = torch.nn.MSELoss()

optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
loss_history = train(model, optimizer, criterion, dataloader, epochs=1000)
plot_loss(loss_history)
