import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    weight = np.zeros((X.shape[1],1))
    y = y.reshape(-1, 1)
    for i in range (iterations):
        y_hat = np.matmul(X,weight)
        loss = sum((y_hat - y)**2)/(2*X.shape[0])
        grad = (np.matmul(np.transpose(X) ,y_hat - y))/X.shape[0]
        weight = weight - alpha* grad

    return weight.flatten()