import numpy as np

def smote(X_minority: np.ndarray, n_synthetic: int, k: int = 5) -> np.ndarray:
    n_sample, n_features = X_minority.shape
    k_actual = min(k, n_sample-1)

    if k_actual<=0 and n_synthetic<=0:
        return np.empty(0,n_features)

    synthetic_data = np.empty((n_synthetic,n_features), dtype=float)

    for idx in range (n_synthetic):
        i = np.random.randint(0,n_sample)
        j= np.random.randint(0,k_actual)
        gap = np.random.random()

        x_i = X_minority[i]

        distances = np.linalg.norm(X_minority-x_i, axis=1)

        neighbor_indices = [m for m in np.argsort(distances) if m!= i]
        x_nn = X_minority[neighbor_indices[j]]

        synthetic_data[idx] = x_i + gap * (x_nn - x_i)

    return synthetic_data    