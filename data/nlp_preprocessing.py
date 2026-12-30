import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        
        words = sorted(set((' '.join([str_ for str_ in positive]) + ' ' + ' '.join([str_ for str_ in negative])).split()))
        n = len(words)
        mapstr = {word:idx for idx, word in zip(range(1, n+1, 1), words)}
        def map_str(x):
            return mapstr[x]

        res = []
        for str_ in positive + negative:
            res.append( list(map(map_str, str_.split())) )

        tensors = [torch.tensor(s, dtype=torch.float32) for s in res]
        res = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.0)

        return res  
