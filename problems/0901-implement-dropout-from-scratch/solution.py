import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if not training:
        return x
    
    mask = torch.rand_like(x) < (1-p)
    return (x*mask)/(1-p)
    pass
