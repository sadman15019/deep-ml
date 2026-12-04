import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:

    indices = np.arange(n_samples).tolist()

    if shuffle:
        np.random.shuffle(indices)

    fold_size,remainder = np.divmod(n_samples,k)
    cur=0
    result= []
    for i in range(k):
        if i < remainder :
            result.append((indices[0:cur]+indices[cur+fold_size+1:n_samples], indices[cur:cur+fold_size+1]))
            cur = cur+fold_size+1

        else:
            result.append((indices[0:cur]+indices[cur+fold_size:n_samples], indices[cur:cur+fold_size]))
            cur = cur+fold_size

    return result
