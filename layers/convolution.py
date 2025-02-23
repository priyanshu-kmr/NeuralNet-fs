import numpy as np

from .activations import ReLU, ReLU_derivative
from .base import Layer


class Im2Col:
    def __init__(self, kernel_size: int, stride: int, padding: int = 0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def transform(self, X):
        N, C, H, W = X.shape
        X_padded = np.pad(
            X,
            ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
            mode="constant",
        )
        H_padded, W_padded = H + 2 * self.padding, W + 2 * self.padding
        k = self.kernel_size
        s = self.stride
        H_out = (H_padded - k) // s + 1
        W_out = (W_padded - k) // s + 1

        shape = (N, C, H_out, W_out, k, k)
        strides = (
            X_padded.strides[0],
            X_padded.strides[1],
            s * X_padded.strides[2],
            s * X_padded.strides[3],
            X_padded.strides[2],
            X_padded.strides[3],
        )
        patches = np.lib.stride_tricks.as_strided(X_padded, shape=shape, strides=strides)
        patches = patches.reshape(N, C * k * k, H_out * W_out)
        cols = patches.transpose(1, 2, 0).reshape(C * k * k, -1)
        return cols, (H_out, W_out)

    def get_indices(self, input_shape):
        N, C, H, W = input_shape
        H_padded, W_padded = H + 2 * self.padding, W + 2 * self.padding
        k = self.kernel_size
        s = self.stride
        H_out = (H_padded - k) // s + 1
        W_out = (W_padded - k) // s + 1

        i0 = np.repeat(np.arange(k), k)
        i0 = np.tile(i0, C)
        i1 = s * np.repeat(np.arange(H_out), W_out)
        j0 = np.tile(np.arange(k), k * C)
        j1 = s * np.tile(np.arange(W_out), H_out)
        i = i0.reshape(-1, 1) + i1.reshape(1, -1)
        j = j0.reshape(-1, 1) + j1.reshape(1, -1)
        k_idx = np.repeat(np.arange(C), k * k).reshape(-1, 1)
        return k_idx, i, j, H_out, W_out

    def inverse_transform(self, cols, input_shape):
        N, C, H, W = input_shape
        H_padded, W_padded = H + 2 * self.padding, W + 2 * self.padding
        X_padded = np.zeros((N, C, H_padded, W_padded))
        k_idx, i, j, H_out, W_out = self.get_indices(input_shape)

        cols_reshaped = cols.reshape(C * self.kernel_size * self.kernel_size, H_out * W_out, N)
        cols_reshaped = cols_reshaped.transpose(2, 0, 1)

        for n in range(N):
            np.add.at(X_padded[n], (k_idx, i, j), cols_reshaped[n])

        if self.padding > 0:
            return X_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return X_padded


class Convolution(Layer):
    """
    Implements a 2D convolution layer.
    """

    def __init__(
        self,
        filters: int = 8,
        kernel_size: int = 3,
        input_shape=None,
        stride: int = 1,
        padding: int = 0,
        activation: callable = ReLU,
    ):
        super().__init__()
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.activation = activation
        self.input_shape = input_shape
        self.im2col = Im2Col(kernel_size, stride, padding)

        if input_shape:
            self.initialize_parameters(input_shape)

    def initialize_parameters(self, input_shape):
        _, C, _, _ = input_shape
        scale = np.sqrt(2.0 / (C * self.kernel_size * self.kernel_size))
        self.W = np.random.randn(self.filters, C, self.kernel_size, self.kernel_size) * scale
        self.b = np.zeros((self.filters, 1))

    def forward_propagation(self, X):
        if not hasattr(self, "W"):
            self.initialize_parameters(X.shape)

        N = X.shape[0]
        self.X = X
        self.X_col, (out_h, out_w) = self.im2col.transform(X)

        W_col = self.W.reshape(self.filters, -1)
        out = np.dot(W_col, self.X_col) + self.b
        out = out.reshape(self.filters, out_h, out_w, N)
        out = out.transpose(3, 0, 1, 2)

        self.Z = out
        self.A = self.activation(self.Z)
        return self.A

    def back_propagation(self, dA, alpha, Y=None, output_layer=False):
        if output_layer:
            dZ = self.A - Y
        else:
            dZ = dA * ReLU_derivative(self.Z)

        dZ_reshaped = dZ.transpose(1, 2, 3, 0).reshape(self.filters, -1)

        dW = np.dot(dZ_reshaped, self.X_col.T)
        dW = dW.reshape(self.W.shape)
        db = np.sum(dZ_reshaped, axis=1, keepdims=True)

        W_reshaped = self.W.reshape(self.filters, -1)
        dX_col = np.dot(W_reshaped.T, dZ_reshaped)
        dX = self.im2col.inverse_transform(dX_col, self.X.shape)

        self.W -= alpha * dW
        self.b -= alpha * db

        return dX
