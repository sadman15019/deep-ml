import numpy as np
from scipy import stats

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    if strategy == 'mean':
        meanList = np.nanmean(data, axis=0)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isnan(data[i,j]):
                    data[i,j] = meanList[j]

    if strategy == 'median':
        medianList = np.nanmedian(data, axis=0)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isnan(data[i,j]):
                    data[i,j] = medianList[j]
    
    if strategy == 'mode':
        modeList = stats.mode(data, axis=0, nan_policy='omit', keepdims=False).mode
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isnan(data[i,j]):
                    data[i,j] = modeList[j]

    return data