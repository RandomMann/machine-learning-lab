import numpy as np

data = np.loadtxt("01_python_fundamentals/data/airfoil_self_noise.dat")

A = data
B = data[:, 0]
C = data.copy()
D = data[:10, :]
E = data[data[:, 0] > 5000]
F = data[:, [0, 2, 4]]
G = data[:, 0:5:2]