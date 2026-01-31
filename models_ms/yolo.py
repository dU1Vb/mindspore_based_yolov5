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
    Bottleneck,
    BottleneckCSP,
    C3,
    C3SPP,
    Concat,
    Contract,
    Conv,
    CrossConv,
    C3x,
    DWConv,
    DWConvTranspose2d,
    Expand,
    Focus,
    SPP,
    SPPF,
    Upsample,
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
        self.concat = ops.Concat(axis=1)  # 多尺度输出沿 axis=1 拼接
        self.concat_last = ops.Concat(axis=-1)  # xy, wh, conf 沿最后一维拼接 (bs,na,ny,nx,2+2+nc+1)
        self.mul = ops.Mul()
        self.add = ops.Add()
        self.pow = ops.Pow()
        self.stack = ops.Stack(axis=2)
        self.expand_dims = ops.ExpandDims()
        self.broadcast_to = ops.BroadcastTo
        
        # For grid generation
        self.stride = None
        self.training = True

    def construct(self, x):
        """Processes input through YOLOv5 layers."""
        z = []  # inference output
        x_reshaped = []  # training output (reshaped)
        for i in range(self.nl):
            x_i = self.m[i](x[i])  # conv
            bs, channels, ny, nx = x_i.shape
            
            # Reshape: (bs, channels, ny, nx) -> (bs, na, no, ny, nx) -> (bs, na, ny, nx, no)
            # channels = na * no
            x_i = self.reshape(x_i, (bs, self.na, self.no, ny, nx))
            x_i = self.transpose(x_i, (0, 1, 3, 4, 2))  # (bs, na, ny, nx, no)

            if not self.training:  # inference
                # Generate grid if needed
                if self.grid[i] is None or (hasattr(self.grid[i], 'shape') and self.grid[i].shape[2:4] != (ny, nx)):
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                # Split predictions: xy, wh, conf
                xy = x_i[..., 0:2]
                wh = x_i[..., 2:4]
                conf = x_i[..., 4:]
                
                xy = self.sigmoid(xy)
                wh = self.sigmoid(wh)
                conf = self.sigmoid(conf)
                
                # Scale and offset
                stride_i = self.stride[i] if isinstance(self.stride, (list, tuple)) else self.stride
                xy = self.mul(self.add(self.mul(xy, 2.0), self.grid[i]), stride_i)
                wh = self.mul(self.pow(self.mul(wh, 2.0), 2.0), self.anchor_grid[i])
                
                # Concatenate along last dim: (2, 2, no-4) -> (no,)
                y = self.concat_last((xy, wh, conf))
                z.append(self.reshape(y, (bs, self.na * nx * ny, self.no)))
            else:
                # Training: return reshaped tensor
                x_reshaped.append(x_i)

        if self.training:
            return x_reshaped  # Return list of (bs, na, ny, nx, no) tensors
        else:
            return (self.concat(z),)

    def _make_grid(self, nx=20, ny=20, i=0):
        """Generates a mesh grid for anchor boxes."""
        shape = (1, self.na, ny, nx, 2)
        
        # Create coordinate grids
        y_coords = Tensor(list(range(ny)), dtype=mstype.float32)
        x_coords = Tensor(list(range(nx)), dtype=mstype.float32)
        
        # Meshgrid - create meshgrid manually
        yv = self.reshape(y_coords, (ny, 1))
        xv = self.reshape(x_coords, (1, nx))
        yv = ops.Tile()(yv, (1, nx))
        xv = ops.Tile()(xv, (ny, 1))
        
        # Stack and expand
        grid = self.stack((xv, yv))  # (ny, nx, 2)
        grid = self.expand_dims(grid, 0)  # (1, ny, nx, 2)
        grid = self.expand_dims(grid, 1)  # (1, 1, ny, nx, 2)
        grid = self.broadcast_to(shape)(grid)
        grid = self.add(grid, Tensor(-0.5, dtype=mstype.float32))  # add grid offset
        
        # Anchor grid
        stride_i = self.stride[i] if isinstance(self.stride, (list, tuple)) else self.stride
        anchor_i = self.anchors[i] if len(self.anchors.shape) == 3 else self.anchors
        anchor_grid = self.reshape(anchor_i, (1, self.na, 1, 1, 2))
        anchor_grid = self.broadcast_to(shape)(anchor_grid)
        anchor_grid = self.mul(anchor_grid, stride_i)
        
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
        if anchors is not None:
            print(f"Overriding model.yaml anchors with anchors={anchors}")
            self.yaml["anchors"] = list(anchors) if isinstance(anchors, (list, tuple)) else anchors  # override yaml value
            
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=[ch])  # model, savelist
        self.names = [str(i) for i in range(self.yaml["nc"])]  # default names
        self.inplace = self.yaml.get("inplace", True)

        # Build strides, anchors
        m = self.model[-1]  # Detect()
        if isinstance(m, Detect):
            def _forward(x):
                return self.construct(x)

            s = 256  # 2x min stride
            m.inplace = self.inplace
            m.training = True  # Set training mode for stride computation
            # Forward to compute stride
            zeros = ops.Zeros()
            dummy_input = zeros((1, ch, s, s), mstype.float32)
            output = _forward(dummy_input)
            # Output is a list of feature maps during training
            if isinstance(output, (list, tuple)) and len(output) > 0:
                # Get the first output to compute stride
                first_output = output[0] if isinstance(output[0], Tensor) else output
                if hasattr(first_output, 'shape') and len(first_output.shape) >= 2:
                    strides = [s / first_output.shape[-2]]
                else:
                    strides = [32.0]
            else:
                strides = [s / output.shape[-2]] if hasattr(output, 'shape') else [32.0]
            m.stride = Tensor(strides, dtype=mstype.float32)
            # Adjust anchors by stride - convert to numpy for division
            stride_np = m.stride.asnumpy().reshape(-1, 1, 1)
            anchors_np = m.anchors.asnumpy()
            m.anchors = Parameter(Tensor(anchors_np / stride_np, dtype=mstype.float32), requires_grad=False)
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
        if not isinstance(m, Detect):
            return
            
        for idx, (mi, s) in enumerate(zip(m.m, m.stride)):
            # Get bias parameter
            if mi.bias is None:
                continue
            bias = mi.bias.asnumpy()
            bias_shape = bias.shape
            b = bias.reshape(m.na, -1)
            
            # Update objectness bias
            s_val = float(s.asnumpy()) if hasattr(s, 'asnumpy') else float(s)
            b[:, 4] += math.log(8 / (640 / s_val) ** 2)  # obj (8 objects per 640 image)
            
            # Update class bias
            if cf is None:
                b[:, 5:5 + m.nc] += math.log(0.6 / (m.nc - 0.99999))  # cls
            else:
                # If class frequencies provided
                pass
            
            # Update bias
            new_bias = Tensor(b.reshape(bias_shape), dtype=mstype.float32)
            mi.bias = Parameter(new_bias, requires_grad=True)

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
            nn.Conv2dTranspose,
            DWConvTranspose2d,
            C3x,
        }:
            c1, c2 = ch[f], args[0]
            if c2 != no:  # if not output
                c2 = make_divisible(c2 * gw, ch_mul)

            args = [c1, c2, *args[1:]]
            if m in {BottleneckCSP, C3, C3x}:
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is nn.Upsample or (isinstance(m, str) and 'Upsample' in m):
            # Replace nn.Upsample with our custom Upsample
            m = Upsample
            # Parse args: [None, scale_factor, mode]
            if len(args) >= 2:
                scale_factor = args[1] if args[1] is not None else 2.0
                mode = args[2] if len(args) > 2 else 'nearest'
                args = [None, scale_factor, mode]
            c2 = ch[f]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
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
        # Calculate number of parameters
        try:
            np = sum(x.size for x in m_.get_parameters())
        except:
            np = 0
        m_.i, m_.f, m_.type, m_.np = i, f, t, np
        print(f"{i:>3}{str(f):>18}{n_:>3}{np:10.0f}  {t:<40}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.SequentialCell(layers), sorted(save)


if __name__ == "__main__":
    """Test model creation."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="models/yolov5s.yaml", help="model.yaml")
    parser.add_argument("--batch-size", type=int, default=1, help="total batch size")
    opt = parser.parse_args()
    
    # Create model
    model = Model(opt.cfg)
    print(f"Model created successfully!")
    print(f"Model parameters: {sum(p.size for p in model.get_parameters())}")