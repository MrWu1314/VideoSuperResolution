import os
import torch
import torch.cuda
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Union
from torchvision.utils import make_grid
from configs import model_conf

Tensor = Union['torch.Tensor', 'tf.Tensor']


def make_layer(block, num_blocks, **kwarg):
    """Make layers by stacking the same blocks.
    Args:
        block (nn.module): nn.module class for basic block.
        num_blocks (int): number of blocks.
    Returns:
        nn.Sequential: Stacked blocks in nn.Sequential.
    """
    layers = []
    for _ in range(num_blocks):
        layers.append(block(**kwarg))
    return nn.Sequential(*layers)


class ResidualBlockNoBN(nn.Module):
    """Residual block without BN.
    It has a style of:
    ::
        ---Conv-ReLU-Conv-+-
         |________________|
    Args:
        mid_channels (int): Channel number of intermediate features.
            Default: 64.
        res_scale (float): Used to scale the residual before addition.
            Default: 1.0.
    """

    def __init__(self, mid_channels=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """Forward function.
        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
        Returns:
            Tensor: Forward results.
        """

        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale


class MSRResNetLiteModel(torch.nn.Module):

    def __init__(self, model_dir: str = '', *args, **kwargs):
        """initialize the video super-resolution model from the `model_dir` path.

        Args:
            model_dir (str): the model path (optional for compatibility).

        """
        torch.nn.Module.__init__(self)

        self.max_seq_len = 1

        # network architecture {'in_nc': 3, 'out_nc': 3, 'nf': 32, 'nb': 8, 'upscale': 2}
        in_nc = 3
        out_nc = 3
        nf = 32  # self.config.model.model_args.nf
        nb = 8  # self.config.model.model_args.nb
        self.upscale = model_conf['rs_multiple']  # 从配置文件读取上采样倍数
        if self.upscale != 2 and self.upscale != 4:
            self.upscale = 4

        self.conv_first = nn.Conv2d(in_nc, nf // 2, 3, 1, 1, bias=True)
        # use stride=2 conv to downsample
        self.conv_down = nn.Conv2d(nf // 2, nf, 3, 2, 1, bias=True)
        self.recon_trunk = make_layer(ResidualBlockNoBN, nb, mid_channels=nf)

        # upsampling
        if self.upscale == 2:
            self.pixel_shuffle = nn.PixelShuffle(2)
            self.upconv2 = nn.Conv2d(nf // 4, nf, 3, 1, 1, bias=True)
            self.conv_last = nn.Conv2d(nf // 4, out_nc, 3, 1, 1, bias=True)
        elif self.upscale == 1:
            self.pixel_shuffle = nn.PixelShuffle(2)
            self.conv_last = nn.Conv2d(nf // 4, out_nc, 3, 1, 1, bias=True)
        elif self.upscale == 4:
            self.pixel_shuffle = nn.PixelShuffle(2)
            self.upconv1 = nn.Conv2d(nf // 4, nf, 3, 1, 1, bias=True)
            self.upconv2 = nn.Conv2d(nf // 4, nf, 3, 1, 1, bias=True)
            self.conv_last = nn.Conv2d(nf // 4, out_nc, 3, 1, 1, bias=True)

        # activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        # 兼容 device 参数，如果没有提供则使用 cpu
        if 'device' in kwargs:
            self.device = kwargs['device']
        else:
            self.device = torch.device('cpu')

    def forward(self, input: Tensor) -> Tensor:
        """Forward pass for training compatibility.
        
        Args:
            input (Tensor): Input tensor with shape (n, c, h, w).

        Returns:
            Tensor: Output tensor.
        """
        if input.ndim == 5:
            input = input.squeeze(1)

        fea = self.lrelu(self.conv_first(input))
        fea = self.lrelu(self.conv_down(fea))
        out = self.recon_trunk(fea)

        out = self.lrelu(self.pixel_shuffle(out))

        if self.upscale == 2:
            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
            out = self.conv_last(out)
            base = F.interpolate(
                input,
                scale_factor=self.upscale,
                mode='bilinear',
                align_corners=False)
            out += base
        elif self.upscale == 1:
            out = self.conv_last(out) + input
        elif self.upscale == 4:
            out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
            out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
            out = self.conv_last(out)
            base = F.interpolate(
                input,
                scale_factor=self.upscale,
                mode='bilinear',
                align_corners=False)
            out += base

        output = torch.clamp(out, 0.0, 1.0)
        return output

    def _inference_forward(self, input: Tensor) -> Dict[str, Tensor]:
        """Inference forward for compatibility with old interface."""
        output = self.forward(input)
        if output.ndim == 4:
            output = output.unsqueeze(1)
        return {'output': output}

    def enhance(self, frame):
        img = np.flip(frame, axis=2)
        img = torch.from_numpy(img / 255.).permute(2, 0, 1).float()
        img = img.unsqueeze(0)
        img = img.to(torch.device(self.device))
        output = self._inference_forward(img)['output'].cpu()
        # 数据后处理
        out_img = tensor2img(output)
        return out_img


def tensor2img(tensor, out_type=np.uint8, min_max=(0, 1)):
    """Convert torch Tensors into image numpy arrays.
    After clamping to (min, max), image values will be normalized to [0, 1].
    For different tensor shapes, this function will have different behaviors:
        1. 4D mini-batch Tensor of shape (N x 3/1 x H x W):
            Use `make_grid` to stitch images in the batch dimension, and then
            convert it to numpy array.
        2. 3D Tensor of shape (3/1 x H x W) and 2D Tensor of shape (H x W):
            Directly change to numpy array.
    Note that the image channel in input tensors should be RGB order. This
    function will convert it to cv2 convention, i.e., (H x W x C) with BGR
    order.
    Args:
        tensor (Tensor | list[Tensor]): Input tensors.
        out_type (numpy type): Output types. If ``np.uint8``, transform outputs
            to uint8 type with range [0, 255]; otherwise, float type with
            range [0, 1]. Default: ``np.uint8``.
        min_max (tuple): min and max values for clamp.
    Returns:
        (Tensor | list[Tensor]): 3D ndarray of shape (H x W x C) or 2D ndarray
        of shape (H x W).
    """
    condition = torch.is_tensor(tensor) or (isinstance(tensor, list) and all(
        torch.is_tensor(t) for t in tensor))
    if not condition:
        raise TypeError(
            f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        # Squeeze two times so that:
        # 1. (1, 1, h, w) -> (h, w) or
        # 3. (1, 3, h, w) -> (3, h, w) or
        # 2. (n>1, 3/1, h, w) -> (n>1, 3/1, h, w)
        _tensor = _tensor.squeeze(0).squeeze(0)
        _tensor = _tensor.float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])
        n_dim = _tensor.dim()
        if n_dim == 4:
            img_np = make_grid(
                _tensor, nrow=int(math.sqrt(_tensor.size(0))),
                normalize=False).numpy()
            img_np = np.transpose(img_np[[2, 1, 0], :, :], (1, 2, 0))
        elif n_dim == 3:
            img_np = _tensor.numpy()
            img_np = np.transpose(img_np[[2, 1, 0], :, :], (1, 2, 0))
        elif n_dim == 2:
            img_np = _tensor.numpy()
        else:
            raise ValueError('Only support 4D, 3D or 2D tensor. '
                             f'But received with dimension: {n_dim}')
        if out_type == np.uint8:
            # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    result = result[0] if len(result) == 1 else result
    return result


# 为兼容性添加别名
SRResNet = MSRResNetLiteModel


def srresnet_model_init(ckpt_path, device):
    kwargs = {'model_args': {'in_nc': 3, 'out_nc': 3, 'nf': 32, 'nb': 8, 'upscale': 2}, 'max_seq_len': 1,
              'device_map': None, 'device': device}
    model_dir = ''
    model = MSRResNetLiteModel(model_dir=model_dir, **kwargs)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.to(torch.device(device))
    return model


class LossFunction(object):
    def __init__(self, device="cpu"):
        self.device = device

    def __call__(self, ref, orig):
        loss_f = nn.MSELoss().to(self.device)
        return loss_f(ref, orig)















