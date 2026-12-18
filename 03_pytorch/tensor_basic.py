import numpy as np
import torch

parameters_x = torch.tensor(2.0, requires_grad=True)
parameters_y = torch.tensor(3.0, requires_grad=True)

model = (parameters_x**2) * parameters_y + 3 * (parameters_y**2)
model.backward()

print(parameters_x.grad, parameters_y.grad)