import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float], running_mean: List[float], running_var: List[float], momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:

        # NumPy-ify these, for computation
        x = np.asarray(x, dtype=float)
        gamma = np.asarray(gamma, dtype=float)
        beta = np.asarray(beta, dtype=float)
        running_mean = np.asarray(running_mean, dtype=float)
        running_var = np.asarray(running_var, dtype=float)

        # During training: normalize using batch statistics, then update running stats
        if training:
            mu_B = x.mean(axis=0)
            var_B = x.var(axis=0)
            x_hat = (x - mu_B) / np.sqrt(var_B + eps)
            running_mean = (1.0 - momentum) * running_mean + momentum * mu_B
            running_var = (1.0 - momentum) * running_var + momentum * var_B

        # During inference: normalize using running stats (no batch stats needed)
        else:
            x_hat = (x - running_mean) / np.sqrt(running_var + eps)

        # Apply affine transform: y = gamma * x_hat + beta
        y = gamma * x_hat + beta

        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        return (
            np.round(y, 4).tolist(),
            np.round(running_mean, 4).tolist(),
            np.round(running_var, 4).tolist()
        )
