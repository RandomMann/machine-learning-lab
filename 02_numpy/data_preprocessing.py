import numpy as np

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
n_samples = data.shape[0]
n_features = data.shape[-1] - 1
print(n_samples, n_features)