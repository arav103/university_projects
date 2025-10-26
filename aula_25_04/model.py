import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNBinary(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.conv3 = nn.Conv2d(64, 128, 5)

        # compute linear size dynamically
        with torch.no_grad():
            x = torch.randn(1, 1, 50, 50)
            x = self._forward_convs(x)
            self.flatten_dim = x.view(1, -1).shape[1]

        self.fc1 = nn.Linear(self.flatten_dim, 512)
        self.fc2 = nn.Linear(512, 2)

    def _forward_convs(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return x

    def forward(self, x):
        x = self._forward_convs(x)
        x = x.view(-1, self.flatten_dim)
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # logits
