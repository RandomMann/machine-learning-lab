import numpy as np

data = np.loadtxt(
    "01_python_fundamentals/data/airfoil_self_noise.dat"
)

n_samples = data.shape[0]
n_features = data.shape[1] - 1

w_ini = np.zeros((n_features,), dtype=data.dtype)
b_ini = np.zeros((1,), dtype=data.dtype)
y_pred =np.zeros((n_samples,), dtype=data.dtype)
bias_column = np.ones((n_samples, 1), dtype=data.dtype)
sample_indices = np.arange(n_samples)
frequencies = np.linspace(200, 20000, 100)
I_matrix = np.eye(n_features, dtype=data.dtype)
first_sample = data[0, :]

print(frequencies.shape)
print(sample_indices.shape)
print(bias_column.ndim, bias_column.shape)
# print(w_ini.shape, b_ini.shape, y_pred.shape)
# print(w_ini.ndim, b_ini.ndim, y_pred.ndim)
print(I_matrix.shape)
print(first_sample)