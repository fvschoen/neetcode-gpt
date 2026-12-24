import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)

        exp_z = z - np.max(z)
        num_ = np.exp( exp_z )
        denom_ = np.sum( np.exp( exp_z ) )

        return np.round( num_ / denom_, 4 )
