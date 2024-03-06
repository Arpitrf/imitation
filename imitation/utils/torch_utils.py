import torch
import torch.nn as nn


class Interpolate(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest-exact'):
        super(Interpolate, self).__init__()
        self.interp = nn.functional.interpolate
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        
    def forward(self, x):
        x = self.interp(x, size=self.size, scale_factor=self.scale_factor, mode=self.mode, align_corners=None)
        return x