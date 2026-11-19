import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    # copy and detach weight, with adding required grad 
    weights = initial_weights.clone().detach().requires_grad_(True)
    bias = torch.tensor(initial_bias, dtype=weights.dtype, requires_grad= True)

    labels = labels.reshape(-1)  # row vector

    mse_values= []

    for i in range (epochs):
        z = features @ weights + bias
        prediction = torch.sigmoid(z)

        mse = torch.mean((prediction - labels) ** 2)

        mse_values.append(round(mse.item(),4))

        #dL/dw and dL/db
        mse.backward()

        #updating param
        with torch.no_grad():
            weights -= learning_rate*weights.grad
            bias -= learning_rate*bias.grad

            weights.grad.zero_()
            bias.grad.zero_()

    
    return ([round(w, 4) for w in weights.tolist()],
        round(bias.item(), 4),
        mse_values)


    pass