import torch
from dataset import load_data, split_data, standardize
from evaluation import evaluate
from model import MLP
from torch.utils.data import DataLoader, TensorDataset
from trainer import train
from visualization import plot_loss

X, y = load_data("01_python_fundamentals/data/airfoil_self_noise.dat")
X_train, X_test, y_train, y_test = split_data(X, y)
X_train_norm, X_test_norm = standardize(X_train, X_test)

dataset_train = TensorDataset(X_train_norm, y_train)
dataset_test = TensorDataset(X_test_norm, y_test)
dataloader_train = DataLoader(dataset_train, batch_size=32, shuffle=True)
dataloader_test = DataLoader(dataset_test, batch_size=32, shuffle=False)

model = MLP()
criterion = torch.nn.MSELoss()

optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
loss_history = train(model, optimizer, criterion, dataloader_train, epochs=1000)
train_MSE = evaluate(model, criterion=criterion, dataloader=dataloader_train)
test_MSE = evaluate(model, criterion=criterion, dataloader=dataloader_test)
print(f"Training MSE: {train_MSE:.4f}")
print(f"Test MSE: {test_MSE:.4f}")
plot_loss(loss_history)
