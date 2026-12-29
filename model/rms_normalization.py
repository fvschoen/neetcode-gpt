import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list

        n = len(x)
        x, gamma = np.asarray(x), np.asarray(gamma)

        rms = np.sqrt((1. / n) * np.sum(np.square(x)) + eps)
        x /= rms

        return np.round(gamma * x,  4).tolist()
