import torch
from torch.utils.data import Dataset

class TensorPairDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.y = y
        pass

    def __len__(self):
        return len(self.X)
        pass

    def __getitem__(self, idx):
        return self.X[idx],self.y[idx]
        pass
