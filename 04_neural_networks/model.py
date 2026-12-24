import torch


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1 = torch.nn.Linear(5, 8)
        self.activation = torch.nn.ReLU()
        self.linear_2 = torch.nn.Linear(8, 1)

    def forward(self, x):
        output_1 = self.linear_1(x)
        output_1_activated = self.activation(output_1)
        output_2 = self.linear_2(output_1_activated)
        return output_2
