# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Common modules for MindSpore."""

import math
from typing import Optional, Tuple

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, Parameter
from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer, HeUniform, Constant


def autopad(k, p=None, d=1):
    """Pads kernel to 'same' output shape, adjusting for optional dilation; returns padding size.
    
    Args:
        k: kernel size
        p: padding
        d: dilation
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class SiLU(nn.Cell):
    """SiLU activation function for MindSpore."""
    
    def __init__(self):
        super().__init__()
        self.sigmoid = ops.Sigmoid()
        self.mul = ops.Mul()
    
    def construct(self, x):
        return self.mul(x, self.sigmoid(x))


class Conv(nn.Cell):
    """Applies a convolution, batch normalization, and activation function to an input tensor."""

    default_act = SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initializes a standard convolution layer with optional batch normalization and activation.
        
        Args:
            c1: input channels
            c2: output channels
            k: kernel size
            s: stride
            p: padding
            g: groups
            d: dilation
            act: activation function
        """
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, k, s, 
            pad_mode='pad',
            padding=autopad(k, p, d),
            group=g,
            dilation=d,
            has_bias=False
        )
        self.bn = nn.BatchNorm2d(c2, momentum=0.03, eps=1e-3)
        if act is True:
            self.act = self.default_act
        elif isinstance(act, nn.Cell):
            self.act = act
        else:
            self.act = nn.Identity()

    def construct(self, x):
        """Applies convolution, batch normalization, and activation."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Applies fused convolution and activation."""
        return self.act(self.conv(x))


class DWConv(Conv):
    """Implements a depth-wise convolution layer with optional activation."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """Initializes a depth-wise convolution layer."""
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.Conv2dTranspose):
    """A depth-wise transpose convolutional layer for upsampling."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """Initializes a depth-wise transpose convolutional layer."""
        super().__init__(
            c1, c2, k, s,
            pad_mode='pad',
            padding=(p1, p1, p2, p2),
            group=math.gcd(c1, c2),
            has_bias=False
        )


class Bottleneck(nn.Cell):
    """A bottleneck layer with optional shortcut and group convolution."""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        """Initializes a standard bottleneck layer."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2
        self.add_op = ops.Add()

    def construct(self, x):
        """Processes input through two convolutions, optionally adds shortcut."""
        if self.add:
            return self.add_op(x, self.cv2(self.cv1(x)))
        else:
            return self.cv2(self.cv1(x))


class BottleneckCSP(nn.Cell):
    """CSP bottleneck layer for feature extraction."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes CSP bottleneck."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, pad_mode='pad', padding=0, has_bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, pad_mode='pad', padding=0, has_bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_, momentum=0.03, eps=1e-3)
        self.act = SiLU()
        self.m = nn.SequentialCell([Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """Performs forward pass."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        y = self.concat((y1, y2))
        return self.cv4(self.act(self.bn(y)))


class C3(nn.Cell):
    """Implements a CSP Bottleneck module with three convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes C3 module."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.SequentialCell([Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """Performs forward propagation."""
        return self.cv3(self.concat((self.m(self.cv1(x)), self.cv2(x))))


class C3x(C3):
    """Extends the C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes C3x module."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.SequentialCell([CrossConv(c_, c_, 3, 1, g, 1.0, shortcut) for _ in range(n)])


class C3SPP(C3):
    """Extends the C3 module with an SPP layer."""

    def __init__(self, c1, c2, k=(5, 9, 13), n=1, shortcut=True, g=1, e=0.5):
        """Initializes a C3 module with SPP layer."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = SPP(c_, c_, k)


class CrossConv(nn.Cell):
    """Implements a cross convolution layer."""

    def __init__(self, c1, c2, k=3, s=1, g=1, e=1.0, shortcut=False):
        """Initializes CrossConv."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, (1, k), (1, s))
        self.cv2 = Conv(c_, c2, (k, 1), (s, 1), g=g)
        self.add = shortcut and c1 == c2
        self.add_op = ops.Add()

    def construct(self, x):
        """Performs feature sampling and expanding."""
        if self.add:
            return self.add_op(x, self.cv2(self.cv1(x)))
        else:
            return self.cv2(self.cv1(x))


class SPP(nn.Cell):
    """Implements Spatial Pyramid Pooling (SPP)."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initializes SPP layer."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.CellList([nn.MaxPool2d(kernel_size=x, stride=1, pad_mode='same') for x in k])
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """Applies convolution and max pooling layers."""
        x = self.cv1(x)
        return self.cv2(self.concat([x] + [m(x) for m in self.m]))


class SPPF(nn.Cell):
    """Implements a fast Spatial Pyramid Pooling (SPPF) layer."""

    def __init__(self, c1, c2, k=5):
        """Initializes YOLOv5 SPPF layer."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, pad_mode='same')
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """Processes input through convolutions and max pooling."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(self.concat((x, y1, y2, self.m(y2))))


class Focus(nn.Cell):
    """Focuses spatial information into channel space using slicing and convolution."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initializes Focus module."""
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """Processes input through Focus mechanism."""
        # x shape: (B, C, H, W)
        # Extract 4 patches: top-left, top-right, bottom-left, bottom-right
        x1 = x[:, :, ::2, ::2]  # top-left
        x2 = x[:, :, 1::2, ::2]  # bottom-left
        x3 = x[:, :, ::2, 1::2]  # top-right
        x4 = x[:, :, 1::2, 1::2]  # bottom-right
        return self.conv(self.concat((x1, x2, x3, x4)))


class Concat(nn.Cell):
    """Concatenates tensors along a specified dimension."""

    def __init__(self, dimension=1):
        """Initializes a Concat module."""
        super().__init__()
        self.d = dimension
        self.concat = ops.Concat(axis=dimension)

    def construct(self, x):
        """Concatenates a list of tensors."""
        if isinstance(x, (list, tuple)):
            return self.concat(x)
        return x


class Contract(nn.Cell):
    """Contracts spatial dimensions into channel dimensions."""

    def __init__(self, gain=2):
        """Initializes Contract module."""
        super().__init__()
        self.gain = gain
        self.reshape = ops.Reshape()

    def construct(self, x):
        """Processes input tensor to expand channel dimensions."""
        b, c, h, w = x.shape
        s = self.gain
        x = self.reshape(x, (b, c, h // s, s, w // s, s))
        x = ops.Transpose()(x, (0, 3, 5, 1, 2, 4))
        return self.reshape(x, (b, c * s * s, h // s, w // s))


class Expand(nn.Cell):
    """Expands spatial dimensions by redistributing channels."""

    def __init__(self, gain=2):
        """Initializes Expand module."""
        super().__init__()
        self.gain = gain
        self.reshape = ops.Reshape()

    def construct(self, x):
        """Processes input tensor to expand spatial dims."""
        b, c, h, w = x.shape
        s = self.gain
        x = self.reshape(x, (b, s, s, c // (s * s), h, w))
        x = ops.Transpose()(x, (0, 3, 4, 1, 5, 2))
        return self.reshape(x, (b, c // (s * s), h * s, w * s))


class Upsample(nn.Cell):
    """Upsample layer for MindSpore that supports scale_factor with nearest mode."""
    
    def __init__(self, size=None, scale_factor=None, mode='nearest'):
        """Initialize Upsample layer.
        
        Args:
            size: Output size (tuple or None)
            scale_factor: Scale factor (float or tuple)
            mode: Interpolation mode ('nearest', 'bilinear', etc.)
        """
        super().__init__()
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.reshape = ops.Reshape()
        self.tile = ops.Tile()
        
    def construct(self, x):
        """Upsample input tensor."""
        if self.mode == 'nearest' and self.scale_factor is not None:
            # For nearest mode with scale_factor, use manual upsampling
            if isinstance(self.scale_factor, (int, float)):
                scale = int(self.scale_factor)
            else:
                scale = int(self.scale_factor[0])
            
            # Manual nearest upsampling
            b, c, h, w = x.shape
            # Repeat pixels
            x = ops.ExpandDims()(x, -1)  # (b, c, h, w, 1)
            x = self.tile(x, (1, 1, 1, 1, scale))  # (b, c, h, w, scale)
            x = self.reshape(x, (b, c, h, w * scale))
            x = ops.ExpandDims()(x, -1)  # (b, c, h, w*scale, 1)
            x = self.tile(x, (1, 1, 1, 1, scale))  # (b, c, h, w*scale, scale)
            x = self.reshape(x, (b, c, h * scale, w * scale))
            return x
        else:
            # Use standard interpolate for other modes
            if self.size is not None:
                return ops.ResizeNearestNeighbor(self.size)(x)
            else:
                # Calculate size from scale_factor
                b, c, h, w = x.shape
                if isinstance(self.scale_factor, (int, float)):
                    new_h, new_w = int(h * self.scale_factor), int(w * self.scale_factor)
                else:
                    new_h, new_w = int(h * self.scale_factor[0]), int(w * self.scale_factor[1])
                return ops.ResizeNearestNeighbor((new_h, new_w))(x)


def make_divisible(x, divisor):
    """Returns x evenly divisible by divisor."""
    return math.ceil(x / divisor) * divisor
