import numpy as np


def ReLU(Z):
    return np.maximum(0, Z)


def softmax(Z):
    exps = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)


def ReLU_derivative(Z):
    return Z > 0
