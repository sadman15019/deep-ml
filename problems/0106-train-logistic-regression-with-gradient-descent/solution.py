import torch

def train_logreg(X: torch.Tensor, y: torch.Tensor, learning_rate: float, iterations: int) -> tuple[list[float], list[float]]:

    X= torch.as_tensor(X, dtype= torch.float64)
    y= torch.as_tensor(y, dtype= torch.float64)

    bias = torch.ones((X.shape[0],1), dtype=torch.float64)
    updated_X = torch.cat([bias,X], dim=1)

    theta = torch.zeros(updated_X.shape[1], dtype=torch.float64, requires_grad=True)

    losses = []
    for i in range(iterations):
        logits = updated_X@theta
        y_hat = torch.sigmoid(logits)

        loss = torch.nn.functional.binary_cross_entropy(y_hat, y , reduction = "sum")

        losses.append(round(loss.item(),4))

        loss.backward()

        with torch.no_grad():
            theta -= learning_rate*theta.grad
            theta.grad.zero_()

    coefficients = [round(val,4) for val in theta.detach().tolist()]
    return (coefficients, losses)