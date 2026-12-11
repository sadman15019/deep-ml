import torch
import torch.nn as nn


def single_neuron_forward(x):
    model = nn.Linear(3,1)

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.2, 0.3]])) # or we could write, neuron.weight = nn.Parameter(torch.tensor([[0.5, -0.2, 0.3]]))
        model.bias.copy_(torch.tensor([0.1]))

    output = model(x) # execute forwared pass

    return output.item()