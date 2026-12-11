import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    x_mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, correction =0,  keepdim=True)

    x_bar = (x-x_mean)/torch.sqrt(var+eps)
    return x_bar*gamma+beta