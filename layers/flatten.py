from .base import Layer


class Flatten(Layer):
    """
    Flatten convolution output to 2D tensor.
    """

    def __init__(self):
        super().__init__()
        self.W = None
        self.b = None

    def forward_propagation(self, input):
        self.input_shape = input.shape
        return input.reshape(input.shape[0], -1)

    def back_propagation(self, dA, alpha, Y=None, output_layer=False):
        return dA.reshape(self.input_shape)
