import numpy as np

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
n_samples = data.shape[0]
n_features = data.shape[-1] - 1
all_features = data[:, :-1]
all_y = data[:, -1]

feature_sum = np.sum((all_features), axis=0, dtype=data.dtype)
feature_mean = feature_sum / n_samples
y_sum = np.sum((all_y), axis=0)
y_mean = y_sum / n_samples
