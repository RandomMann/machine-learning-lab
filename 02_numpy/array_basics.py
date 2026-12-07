import numpy as np

data = np.loadtxt(
    "01_python_fundamentals/data/airfoil_self_noise.dat"
)

print(data.ndim)
print(data.shape)
print(data.size)
print(data.dtype)