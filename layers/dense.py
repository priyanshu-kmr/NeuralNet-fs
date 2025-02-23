from typing import Callable

import numpy as np

from .activations import ReLU, ReLU_derivative
from .base import Layer


class Dense(Layer):
    """
    Initializes a dense layer.
    """

    def __init__(self, input_dims, units: int, activation: Callable = ReLU, regularizar=None):
        self.units = units
        self.activation = activation
        self.W = np.random.randn(input_dims, units) * np.sqrt(2.0 / input_dims)
        self.b = np.zeros((1, units))
        self.regularizar = regularizar

    def forward_propagation(self, X):
        self.X = X
        self.Z = np.dot(X, self.W) + self.b
        self.A = self.activation(self.Z)
        return self.A

    def back_propagation(self, dA, alpha, Y=None, output_layer=False):
        batch_size = self.X.shape[0]

        if output_layer:
            dZ = self.A - Y
        else:
            dZ = dA * ReLU_derivative(self.Z)

        dW = np.dot(self.X.T, dZ) / batch_size
        db = np.sum(dZ, axis=0, keepdims=True) / batch_size
        dX_prev = np.dot(dZ, self.W.T)

        self.W -= alpha * dW
        self.b -= alpha * db

        return dX_prev
