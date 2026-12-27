import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        
        make_np_array = lambda v: np.asarray(v, dtype=np.float64)
        x, W1, b1, W2, b2, y_true = (make_np_array(v) for v in (x, W1, b1, W2, b2, y_true))

        def rfmt(x):
            return np.round(x, 4).tolist()

        def sigmoid(z):
            return 1. / (1. + np.exp(-1. * z))

        def relu(z):
            return np.maximum(0, z)

        res = {}

        n = y_true.shape[0]
        z1 = np.dot(x, W1.T) + b1
        h = relu(z1)

        z2 = np.dot(h, W2.T) + b2
        y_hat = z2

        loss = np.mean((y_hat - y_true)**2)
        res['loss'] = float(np.round(loss, 4))

        dL_dz2 = (2. * (z2 - y_true)) / n
        dL_dW2 = np.outer(dL_dz2, h)
        res['dW2'], res['db2'] = rfmt(dL_dW2), rfmt(dL_dz2)

        dL_dh = np.dot(dL_dz2, W2)
        dL_dz1 = np.multiply(dL_dh, z1 > 0)
        dL_dW1 = np.outer(dL_dz1, x)

        res['dW1'], res['db1'] = rfmt(dL_dW1), rfmt(dL_dz1)

        return res



    
