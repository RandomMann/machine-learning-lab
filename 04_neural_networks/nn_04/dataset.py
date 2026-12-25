import numpy as np
import torch


def load_data(file_path):

    data = np.loadtxt(file_path)
    data = torch.tensor(data, dtype=torch.float32)

    X = data[:, 0:5]
    y = data[:, 5:6]

    return X, y


def standardize(X):

    X_mean = torch.mean(X, dim=0, keepdim=True)
    X_std = torch.std(X, dim=0, keepdim=True)
    X_norm = (X - X_mean) / X_std

    return X_norm
