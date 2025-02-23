from abc import ABC


class Layer(ABC):
    """
    Parent class for all layer types.
    """

    def forward_propagation(self, *args, **kwargs):
        raise NotImplementedError

    def back_propagation(self, *args, **kwargs):
        raise NotImplementedError
