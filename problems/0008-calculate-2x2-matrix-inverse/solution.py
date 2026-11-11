import numpy as np
def inverse_2x2(matrix: list[list[float]]) -> list[list[float]] | None:
    try:
        return np.linalg.inv(matrix)
    except:
        return 'None'
    pass