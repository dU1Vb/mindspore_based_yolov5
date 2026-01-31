# MindSpore version of YOLOv5 models
"""MindSpore YOLOv5 models."""
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLO-specific modules for MindSpore."""

import contextlib
import math
import yaml
from copy import deepcopy
from pathlib import Path

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, Parameter
from mindspore.common import dtype as mstype

from models_ms.common import (
    C3,
    C3SPP,
    Concat,
    Contract,
    Conv,
    CrossConv,
    DWConv,
    DWConvTranspose2d,
    Expand,
    Focus,
    SPP,
    SPPF,
    make_divisible,
)


class Detect(nn.Cell):
    """YOLOv5 Detect head for processing input tensors and generating detection outputs."""

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True):
        """Initializes YOLOv5 detection layer."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [None] * self.nl  # init grid
        self.anchor_grid = [None] * self.nl  # init anchor grid
        
        # Convert anchors to Parameter (equivalent to register_buffer in PyTorch)
        anchors_tensor = Tensor(anchors, dtype=mstype.float32).view(self.nl, -1, 2)
        self.anchors = Parameter(anchors_tensor, requires_grad=False)
        
        self.m = nn.CellList([nn.Conv2d(x, self.no * self.na, 1, pad_mode='pad', padding=0, has_bias=True) for x in ch])
        self.inplace = inplace
        
        # Operations
        self.sigmoid = ops.Sigmoid()
        self.reshape = ops.Reshape()
        self.transpose = ops.Transpose()
        self.concat = ops.Concat(axis=1)
        self.split = ops.Split(axis=-1, output_num=3)
        self.mul = ops.Mul()
        self.add = ops.Add()
        self.pow = ops.Pow()
        
        # For grid generation
        self.stride = None
        self.training = True

    def construct(self, x):
        """Processes input through YOLOv5 layers."""
        z = []  # inference output
        for i in range(self.nl):
            x_i = self.m[i](x[i])  # conv
            bs, _, ny, nx = x_i.shape
            
            # Reshape: (bs, 255, ny, nx) -> (bs, 3, ny, nx, 85)
            x_i = self.reshape(x_i, (bs, self.na, self.no, ny, nx))
            x_i = self.transpose(x_i, (0, 1, 3, 4, 2))

            if not self.training:  # inference
                # Generate grid if needed
                if self.grid[i] is None or self.grid[i].shape[2:4] != (ny, nx):
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                # Split predictions
                xy, wh, conf = self.split(x_i)
                xy = self.sigmoid(xy)
                wh = self.sigmoid(wh)
                conf = self.sigmoid(conf)
                
                # Scale and offset
                xy = self.mul(self.add(self.mul(xy, 2.0), self.grid[i]), self.stride[i])
                wh = self.mul(self.pow(self.mul(wh, 2.0), 2.0), self.anchor_grid[i])
                
                # Concatenate
                y = self.concat((xy, wh, conf))
                z.append(self.reshape(y, (bs, self.na * nx * ny, self.no)))

        return x if self.training else (self.concat(z),)

    def _make_grid(self, nx=20, ny=20, i=0):
        """Generates a mesh grid for anchor boxes."""
        shape = (1, self.na, ny, nx, 2)
        
        # Create coordinate grids
        y_coords = Tensor(list(range(ny)), dtype=mstype.float32)
        x_coords = Tensor(list(range(nx)), dtype=mstype.float32)
        
        # Meshgrid
        yv, xv = ops.Meshgrid(indexing='ij')((y_coords, x_coords))
        
        # Stack and expand
        grid = ops.Stack(axis=2)((xv, yv))
        grid = ops.ExpandDims()(grid, 0)  # (1, ny, nx, 2)
        grid = ops.ExpandDims()(grid, 1)  # (1, 1, ny, nx, 2)
        grid = ops.BroadcastTo(shape)(grid)
        grid = self.add(grid, -0.5)  # add grid offset
        
        # Anchor grid
        anchor_grid = self.reshape(self.anchors[i], (1, self.na, 1, 1, 2))
        anchor_grid = ops.BroadcastTo(shape)(anchor_grid)
        anchor_grid = self.mul(anchor_grid, self.stride[i])
        
        return grid, anchor_grid


class BaseModel(nn.Cell):
    """YOLOv5 base model."""

    def construct(self, x, profile=False, visualize=False):
        """Executes a single-scale inference or training pass."""
        return self._forward_once(x, profile, visualize)

    def _forward_once(self, x, profile=False, visualize=False):
        """Performs a forward pass on the YOLOv5 model."""
        y = []  # outputs
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                if isinstance(m.f, int):
                    x = y[m.f]
                else:
                    x = [x if j == -1 else y[j] for j in m.f]
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
        return x


class DetectionModel(BaseModel):
    """YOLOv5 detection model class for object detection tasks."""

    def __init__(self, cfg="yolov5s.yaml", ch=3, nc=None, anchors=None):
        """Initializes YOLOv5 model."""
        super().__init__()
        if isinstance(cfg, dict):
            self.yaml = cfg  # model dict
        else:  # is *.yaml
            self.yaml_file = Path(cfg).name
            with open(cfg, encoding="ascii", errors="ignore") as f:
                self.yaml = yaml.safe_load(f)  # model dict

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            print(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override yaml value
        if anchors:
            print(f"Overriding model.yaml anchors with anchors={anchors}")
            self.yaml["anchors"] = round(anchors)  # override yaml value
            
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=[ch])  # model, savelist
        self.names = [str(i) for i in range(self.yaml["nc"])]  # default names
        self.inplace = self.yaml.get("inplace", True)

        # Build strides, anchors
        m = self.model[-1]  # Detect()
        if isinstance(m, Detect):
            def _forward(x):
                return self.construct(x)[0] if isinstance(m, Detect) else self.construct(x)

            s = 256  # 2x min stride
            m.inplace = self.inplace
            # Forward to compute stride
            dummy_input = Tensor(ops.Zeros()((1, ch, s, s), mstype.float32))
            output = _forward(dummy_input)
            if isinstance(output, (list, tuple)):
                strides = [s / x.shape[-2] for x in output]
            else:
                strides = [s / output.shape[-2]]
            m.stride = Tensor(strides, dtype=mstype.float32)
            m.anchors = self.mul(m.anchors, 1.0 / m.stride.view(-1, 1, 1))
            self.stride = m.stride
            self._initialize_biases()  # only run once

        # Init weights
        self._initialize_weights()

    def construct(self, x, augment=False, profile=False, visualize=False):
        """Performs single-scale or augmented inference."""
        if augment:
            return self._forward_augment(x)  # augmented inference
        return self._forward_once(x, profile, visualize)  # single-scale inference, train

    def _forward_augment(self, x):
        """Performs augmented inference across different scales and flips."""
        # Simplified version - can be expanded later
        return self._forward_once(x)

    def _initialize_biases(self, cf=None):
        """Initializes biases for YOLOv5's Detect() module."""
        m = self.model[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):
            # Get bias parameter
            bias = mi.bias
            bias_shape = bias.shape
            b = self.reshape(bias, (m.na, -1))
            
            # Update objectness bias
            b[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            
            # Update class bias
            if cf is None:
                b[:, 5:5 + m.nc] += math.log(0.6 / (m.nc - 0.99999))  # cls
            else:
                # If class frequencies provided
                pass
            
            # Update bias
            mi.bias = Parameter(self.reshape(b, bias_shape), requires_grad=True)

    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.model.cells():
            if isinstance(m, nn.Conv2d):
                # Kaiming initialization
                m.weight.set_data(initializer(HeUniform(), m.weight.shape, m.weight.dtype))
                if m.bias is not None:
                    m.bias.set_data(initializer(Constant(0.0), m.bias.shape, m.bias.dtype))
            elif isinstance(m, nn.BatchNorm2d):
                m.gamma.set_data(initializer(Constant(1.0), m.gamma.shape, m.gamma.dtype))
                m.beta.set_data(initializer(Constant(0.0), m.beta.shape, m.beta.dtype))


Model = DetectionModel  # retain YOLOv5 'Model' class for backwards compatibility


def parse_model(d, ch):
    """Parses a YOLOv5 model from a dict."""
    anchors, nc, gd, gw, act, ch_mul = (
        d["anchors"],
        d["nc"],
        d["depth_multiple"],
        d["width_multiple"],
        d.get("activation"),
        d.get("channel_multiple"),
    )
    
    if act:
        # Set default activation if specified
        Conv.default_act = eval(act) if isinstance(act, str) else act
        print(f"activation: {act}")
    if not ch_mul:
        ch_mul = 8
        
    na = (len(anchors[0]) // 2) if isinstance(anchors, list) else anchors
    no = na * (nc + 5)  # number of outputs = anchors * (classes + 5)

    layers, save, c2 = [], [], ch[-1]
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        m = eval(m) if isinstance(m, str) else m
        for j, a in enumerate(args):
            with contextlib.suppress(NameError):
                args[j] = eval(a) if isinstance(a, str) else a

        n = n_ = max(round(n * gd), 1) if n > 1 else n
        if m in {
            Conv,
            DWConv,
            Bottleneck,
            SPP,
            SPPF,
            Focus,
            CrossConv,
            BottleneckCSP,
            C3,
            C3SPP,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
        }:
            c1, c2 = ch[f], args[0]
            if c2 != no:  # if not output
                c2 = make_divisible(c2 * gw, ch_mul)

            args = [c1, c2, *args[1:]]
            if m in {BottleneckCSP, C3, C3Ghost, C3x}:
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in {Detect}:
            args.append([ch[x] for x in f])
            if isinstance(args[1], int):  # number of anchors
                args[1] = [list(range(args[1] * 2))] * len(f)
        elif m is Contract:
            c2 = ch[f] * args[0] ** 2
        elif m is Expand:
            c2 = ch[f] // args[0] ** 2
        else:
            c2 = ch[f]

        m_ = nn.SequentialCell([m(*args) for _ in range(n)]) if n > 1 else m(*args)
        t = str(m)[8:-2].replace("__main__.", "")
        np = sum(x.size for x in m_.get_parameters())  # number params
        m_.i, m_.f, m_.type, m_.np = i, f, t, np
        print(f"{i:>3}{str(f):>18}{n_:>3}{np:10.0f}  {t:<40}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.SequentialCell(layers), sor