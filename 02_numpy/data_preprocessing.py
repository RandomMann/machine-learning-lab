import numpy as np

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")
n_samples = data.shape[0]
n_features = data.shape[-1] - 1
all_features = data[:, :-1]
all_y = data[:, -1]

# Calculate feature statistics
feature_sum = np.sum(all_features, axis=0)
feature_mean_2d = np.mean(all_features, axis=0, keepdims=True)
feature_var = np.var(all_features, axis=0)
feature_std_2d = np.std(all_features, axis=0, keepdims=True)

# Calculate target and frequency means
y_mean = np.mean(all_y)
frequency_mean = np.mean(data[:, 0])

# Calculate feature ranges
feature_max = np.max(all_features, axis=0)
feature_min = np.min(all_features, axis=0)
feature_range = feature_max - feature_min

X_centered = all_features - feature_mean_2d
X_standardized = X_centered / feature_std_2d
print(X_centered.shape, X_standardized.shape)
