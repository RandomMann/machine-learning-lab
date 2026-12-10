
import numpy as np


# 1. Load dataset
data = np.loadtxt(
    "01_python_fundamentals/data/airfoil_self_noise.dat"
)

n_samples = data.shape[0]
n_features = data.shape[1] - 1


# 2. Extract features and targets
all_features = data[:, :-1]
all_y = data[:, -1]


# 3. Initialize model parameters
w_ini = np.zeros(n_features, dtype=data.dtype)
b_ini = np.zeros(1, dtype=data.dtype)
y_pred = np.zeros(n_samples, dtype=data.dtype)


# 4. Construct augmented feature matrix and weights
bias_column = np.ones((n_samples, 1), dtype=data.dtype)

X_aug = np.concatenate((all_features, bias_column), axis=1)
w_aug = np.concatenate((w_ini, b_ini), axis=0)


# 5. Validate array shapes
assert all_features.shape == (n_samples, n_features)
assert all_y.shape == (n_samples,)
assert X_aug.shape == (n_samples, n_features + 1)
assert w_aug.shape == (n_features + 1,)


# 6. Calculate prediction errors
errors = y_pred - all_y
squared_errors = errors ** 2
absolute_errors = abs(errors)
mse = np.mean(squared_errors)
mae = np.mean(absolute_errors)
weighted_features = all_features * w_ini
y_pred = np.sum((weighted_features), axis=1) + b_ini

# Method 1: Standard linear regression
y_pred = (all_features @ w_ini) + b_ini
# Method 2: Augmented matrix
y_pred_aug = X_aug @ w_aug

print(mse.shape, mse)
print(mae.shape, mae)
print(weighted_features.shape)
print(y_pred.shape, y_pred_aug.shape)