import numpy as np
import torch
from sklearn.model_selection import train_test_split


def load_data(file_path):

    data = np.loadtxt(file_path)
    data = torch.tensor(data, dtype=torch.float32)

    X = data[:, 0:5]
    y = data[:, 5:6]

    return X, y


def split_data(X, y, test_size=0.2):

    result = train_test_split(X, y, test_size=test_size, random_state=42)
    X_train, X_test, y_train, y_test = result

    return X_train, X_test, y_train, y_test


def standardize(X_train, X_test):

    X_train_mean = torch.mean(X_train, dim=0, keepdim=True)
    X_train_std = torch.std(X_train, dim=0, keepdim=True)
    X_train_norm = (X_train - X_train_mean) / X_train_std
    X_test_norm = (X_test - X_train_mean) / X_train_std

    return X_train_norm, X_test_norm
