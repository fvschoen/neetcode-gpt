import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)

        def sigmoid(z):
            return 1. / (1. + np.exp(-1. * z))
        
        dot = np.dot(x, w)
        term = dot + b

        if activation == 'sigmoid':
            act = sigmoid(term)
        elif activation == 'relu':
            act = np.maximum(0., term)

        return np.round(act, 5)


