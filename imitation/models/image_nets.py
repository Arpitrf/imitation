import torch
import torch.nn as nn
import math
import numpy as np
import cv2
from torchvision import transforms
from torchvision import models as vision_models
from imitation.utils.torch_utils import Interpolate

# Resnet
class ResNet18Conv(nn.Module):
    """
    A ResNet18 block that can be used to process input images.
    """
    def __init__(self, input_channel=3):
        """
        Args:
            input_channel (int): number of input channels for input images to the network.
                If not equal to 3, modifies first conv layer in ResNet to handle the number
                of input channels.
            pretrained (bool): if True, load pretrained weights for all ResNet layers.
            input_coord_conv (bool): if True, use a coordinate convolution for the first layer
                (a convolution where input channels are modified to encode spatial pixel location)
        """
        super(ResNet18Conv, self).__init__()
        net = vision_models.resnet18(weights=None)

        if input_channel != 3:
            net.conv1 = nn.Conv2d(input_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # cut the last fc layer
        self._input_channel = input_channel
        self.nets = torch.nn.Sequential(*(list(net.children())[:-2]))

    def output_shape(self, input_shape):
        """
        Function to compute output shape from inputs to this module. 

        Args:
            input_shape (iterable of int): shape of input. Does not include batch dimension.
                Some modules may not need this argument, if their output does not depend 
                on the size of the input, or if they assume fixed size input.

        Returns:
            out_shape ([int]): list of integers corresponding to output shape
        """
        assert(len(input_shape) == 3)
        out_h = int(math.ceil(input_shape[1] / 32.))
        out_w = int(math.ceil(input_shape[2] / 32.))
        return [512, out_h, out_w]

    def forward(self, inputs):
        x = self.nets(inputs)
        if list(self.output_shape(list(inputs.shape)[1:])) != list(x.shape)[1:]:
            raise ValueError('Size mismatch: expect size %s, but got size %s' % (
                str(self.output_shape(list(inputs.shape)[1:])), str(list(x.shape)[1:]))
            )
        return x

# ViT
class VisionTransformer(nn.Module):

    def __init__(self):
        super(ResNet18Conv, self).__init__()
        self.net = None


class ImageDecoder(nn.Module):

    def __init__(self, input_dim, img_shape):
        super().__init__()

        start_channels = 128
        net = [nn.Linear(input_dim, 2048), nn.ReLU(), nn.Unflatten(1, (start_channels, 4, 4))]
        
        c, w, h = img_shape
        assert w == h, 'width and height must be the same'
        
        size_upper_bound = (int(np.log2(w)) - 2)

        for i in range(size_upper_bound):
            out_channels = max(4, start_channels//2)

            net.append(Interpolate(scale_factor=2)) 
            net.append(nn.Conv2d(in_channels=start_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1))
            net.append(nn.BatchNorm2d(out_channels))
            net.append(nn.ReLU())

            start_channels = max(4, start_channels//2)
        
        net.extend([
                    Interpolate(size=(w, h)),
                    nn.Conv2d(in_channels=start_channels, out_channels=c, kernel_size=3, stride=1, padding=1),
                    nn.Sigmoid()
                ])

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class AutoEncoders(nn.Module):
    def __init__(self, img_shape):
        super().__init__()

        self.encoder = ResNet18Conv()
        encoder_shape = self.encoder.output_shape(img_shape)
        self.decoder = ImageDecoder(np.prod(encoder_shape), img_shape)

    def forward(self, x):
        return self.decoder(torch.flatten(self.encoder(x), start_dim=1))

if __name__=="__main__":

    import h5py
    with h5py.File('../data/color_lift_n50.h5', 'r') as f:
        images = f['data']['demo_0']['obs']['agentview_image'][:]

    images = torch.tensor(images, dtype=torch.float32, requires_grad=False).permute(0,3,1,2)/255
    img_shape = images.shape[1:]


    autoencoder = AutoEncoders(img_shape)
    out = autoencoder(images)

    optim = torch.optim.Adam(autoencoder.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    for i in range(500):
        optim.zero_grad()
        out = autoencoder(images)
        loss = loss_fn(out, images)
        loss.backward()
        optim.step()
        print(loss.item())

        out = out.cpu().detach().numpy()

        cv2.imshow('a', np.concatenate([images[0].cpu().detach().numpy().transpose(1,2,0), out[0].transpose(1,2,0)], axis=1))
        cv2.waitKey(1)

    