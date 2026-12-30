import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        # Architecture: Linear(784, 512) -> ReLU -> Dropout(0.2) -> Linear(512, 10) -> Sigmoid
        self.network = None
        self.hidden1 = nn.Linear(784, 512)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(p=0.2)
        self.output = nn.Linear(512, 10)
        self.sigmoid = nn.Sigmoid()
        
        self.network = nn.Sequential(
            OrderedDict([
            ("linear1", self.hidden1),
            ("relu1", self.relu1),
            ("dropout", self.dropout1),
            ("linear2", self.output),
            ("sigmoid1", self.sigmoid)]
            )
        )

    def forward(self, images: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        # images shape: (batch_size, 784)
        # Return the model's prediction to 4 decimal places
        
        with torch.no_grad():
            return torch.round(self.network(images), decimals=4)

