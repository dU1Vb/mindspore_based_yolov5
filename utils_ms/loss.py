# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Loss functions for MindSpore."""

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
from mindspore import Tensor
from mindspore.common import dtype as mstype


def smooth_BCE(eps=0.1):
    """Returns label smoothing BCE targets."""
    return 1.0 - 0.5 * eps, 0.5 * eps


def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    """Calculate IoU between boxes - simplified version for MindSpore."""
    # Convert to xyxy format
    minimum = ops.Minimum()
    maximum = ops.Maximum()
    clip_by_value = ops.clip_by_value
    
    # Check shapes
    box1_shape = box1.shape
    box2_shape = box2.shape
    
    if len(box1_shape) == 2 and box1_shape[1] == 4:
        # (n, 4) format
        if xywh:
            # box format: (x, y, w, h)
            box1_np = box1.asnumpy()
            box2_np = box2.asnumpy()
            
            x1_1, y1_1, w1, h1 = box1_np[:, 0], box1_np[:, 1], box1_np[:, 2], box1_np[:, 3]
            x2_1, y2_1, w2, h2 = box2_np[:, 0], box2_np[:, 1], box2_np[:, 2], box2_np[:, 3]
            
            x1_1 = Tensor(x1_1, dtype=box1.dtype)
            y1_1 = Tensor(y1_1, dtype=box1.dtype)
            w1 = Tensor(w1, dtype=box1.dtype)
            h1 = Tensor(h1, dtype=box1.dtype)
            x2_1 = Tensor(x2_1, dtype=box2.dtype)
            y2_1 = Tensor(y2_1, dtype=box2.dtype)
            w2 = Tensor(w2, dtype=box2.dtype)
            h2 = Tensor(h2, dtype=box2.dtype)
            w1_, h1_ = w1 / 2, h1 / 2
            w2_, h2_ = w2 / 2, h2 / 2
            b1_x1 = x1_1 - w1_
            b1_x2 = x1_1 + w1_
            b1_y1 = y1_1 - h1_
            b1_y2 = y1_1 + h1_
            b2_x1 = x2_1 - w2_
            b2_x2 = x2_1 + w2_
            b2_y1 = y2_1 - h2_
            b2_y2 = y2_1 + h2_
        else:
            # box format: (x1, y1, x2, y2)
            box1_np = box1.asnumpy()
            box2_np = box2.asnumpy()
            b1_x1, b1_y1, b1_x2, b1_y2 = box1_np[:, 0], box1_np[:, 1], box1_np[:, 2], box1_np[:, 3]
            b2_x1, b2_y1, b2_x2, b2_y2 = box2_np[:, 0], box2_np[:, 1], box2_np[:, 2], box2_np[:, 3]
            b1_x1 = Tensor(b1_x1, dtype=box1.dtype)
            b1_y1 = Tensor(b1_y1, dtype=box1.dtype)
            b1_x2 = Tensor(b1_x2, dtype=box1.dtype)
            b1_y2 = Tensor(b1_y2, dtype=box1.dtype)
            b2_x1 = Tensor(b2_x1, dtype=box2.dtype)
            b2_y1 = Tensor(b2_y1, dtype=box2.dtype)
            b2_x2 = Tensor(b2_x2, dtype=box2.dtype)
            b2_y2 = Tensor(b2_y2, dtype=box2.dtype)
    else:
        raise ValueError(f"Unexpected box shape: box1={box1_shape}, box2={box2_shape}")

    # Intersection area
    inter_x1 = maximum(b1_x1, b2_x1)
    inter_x2 = minimum(b1_x2, b2_x2)
    inter_y1 = maximum(b1_y1, b2_y1)
    inter_y2 = minimum(b1_y2, b2_y2)
    inter_w = clip_by_value(inter_x2 - inter_x1, Tensor(0.0), Tensor(float('inf')))
    inter_h = clip_by_value(inter_y2 - inter_y1, Tensor(0.0), Tensor(float('inf')))
    inter = inter_w * inter_h

    # Union area
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    union = w1 * h1 + w2 * h2 - inter + eps

    # IoU
    iou = inter / union
    
    if CIoU:
        # CIoU calculation
        cw = maximum(b1_x2, b2_x2) - minimum(b1_x1, b2_x1)
        ch = maximum(b1_y2, b2_y2) - minimum(b1_y1, b2_y1)
        c2 = cw ** 2 + ch ** 2 + eps
        rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
        v = (4 / (np.pi ** 2)) * ops.Pow()(ops.atan(w2 / (h2 + eps)) - ops.atan(w1 / (h1 + eps)), 2)
        alpha = v / (v - iou + (1 + eps))
        return iou - (rho2 / c2 + v * alpha)
    
    return iou


class BCEWithLogitsLoss(nn.Cell):
    """BCE with logits loss for MindSpore."""
    
    def __init__(self, pos_weight=None):
        super().__init__()
        self.pos_weight = pos_weight
        self.sigmoid = ops.Sigmoid()
        self.log = ops.Log()
        self.reduce_mean = ops.ReduceMean()
        
    def construct(self, pred, target):
        """Compute BCE loss."""
        # pred: logits, target: labels
        max_val = (-pred).clip(min=0)
        loss = pred - pred * target + max_val + ((-max_val).exp() + (-pred - max_val).exp()).log()
        
        if self.pos_weight is not None:
            pos_weight = self.pos_weight
            loss = target * pos_weight * loss + (1 - target) * loss
        
        return self.reduce_mean(loss)


class ComputeLoss(nn.Cell):
    """Computes the total loss for YOLOv5 model predictions."""

    def __init__(self, model, autobalance=False):
        """Initializes ComputeLoss with model and autobalance option."""
        super().__init__()
        h = model.hyp  # hyperparameters

        # Define criteria
        self.BCEcls = BCEWithLogitsLoss(pos_weight=Tensor([h["cls_pw"]], dtype=mstype.float32))
        self.BCEobj = BCEWithLogitsLoss(pos_weight=Tensor([h["obj_pw"]], dtype=mstype.float32))

        # Class label smoothing
        self.cp, self.cn = smooth_BCE(eps=h.get("label_smoothing", 0.0))

        m = model.model[-1]  # Detect() module
        self.balance = {3: [4.0, 1.0, 0.4]}.get(m.nl, [4.0, 1.0, 0.25, 0.06, 0.02])
        self.ssi = list(m.stride.asnumpy()).index(16) if autobalance else 0
        self.gr = 1.0
        self.hyp = h
        self.autobalance = autobalance
        self.na = m.na
        self.nc = m.nc
        self.nl = m.nl
        self.anchors = m.anchors
        
        # Operations
        self.zeros = ops.Zeros()
        self.zeros_like = ops.ZerosLike()
        self.ones = ops.Ones()
        self.ones_like = ops.OnesLike()
        self.sigmoid = ops.Sigmoid()
        self.cat = ops.Concat(axis=1)
        self.split = ops.Split(axis=-1, output_num=4)
        self.reduce_mean = ops.ReduceMean()
        self.clamp = ops.clip_by_value
        self.pow = ops.Pow()
        self.maximum = ops.Maximum()
        self.minimum = ops.Minimum()
        self.arange = ops.arange
        self.stack = ops.Stack(axis=0)
        self.reshape = ops.Reshape()
        self.transpose = ops.Transpose()

    def construct(self, p, targets):
        """Performs forward pass, calculating class, box, and object loss."""
        lcls = self.zeros((1,), mstype.float32)
        lbox = self.zeros((1,), mstype.float32)
        lobj = self.zeros((1,), mstype.float32)
        tcls, tbox, indices, anchors = self.build_targets(p, targets)

        # Losses
        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]
            # pi should already be (bs, na, ny, nx, no) from Detect layer
            # Get shape - use asnumpy to avoid graph issues
            try:
                pi_shape = pi.shape
                if len(pi_shape) == 5:
                    bs, na, ny, nx, no = pi_shape
                else:
                    # Fallback: try to infer from shape
                    pi_np = pi.asnumpy()
                    if len(pi_np.shape) == 4:
                        bs, channels, ny, nx = pi_np.shape
                        no = self.nc + 5
                        na = channels // no
                        # Reshape using numpy then convert back
                        pi_np = pi_np.reshape(bs, na, no, ny, nx).transpose(0, 1, 3, 4, 2)
                        pi = Tensor(pi_np, dtype=pi.dtype)
                        bs, na, ny, nx, no = pi.shape
                    else:
                        raise ValueError(f"Unexpected pi shape: {pi_np.shape}")
            except Exception as e:
                # If shape access fails, use numpy
                pi_np = pi.asnumpy()
                if len(pi_np.shape) == 5:
                    bs, na, ny, nx, no = pi_np.shape
                elif len(pi_np.shape) == 4:
                    bs, channels, ny, nx = pi_np.shape
                    no = self.nc + 5
                    na = channels // no
                    pi_np = pi_np.reshape(bs, na, no, ny, nx).transpose(0, 1, 3, 4, 2)
                    pi = Tensor(pi_np, dtype=pi.dtype)
                    bs, na, ny, nx, no = pi.shape
                else:
                    raise ValueError(f"Unexpected pi shape: {pi_np.shape}, error: {e}")
            
            tobj = self.zeros((bs, na, ny, nx), mstype.float32)

            n = b.shape[0]
            if n > 0:
                # Get predictions for matched targets
                # Extract predictions for matched anchors
                # Convert indices to numpy for indexing
                b_np = b.asnumpy()
                a_np = a.asnumpy()
                gj_np = gj.asnumpy()
                gi_np = gi.asnumpy()
                
                # Extract using numpy indexing then convert back
                pi_np = pi.asnumpy()
                matched_preds = pi_np[b_np, a_np, gj_np, gi_np]  # (n, no)
                matched_preds = Tensor(matched_preds, dtype=mstype.float32)
                
                pxy = matched_preds[:, :2]
                pwh = matched_preds[:, 2:4]
                pcls = matched_preds[:, 5:5+self.nc]

                # Regression
                pxy = self.sigmoid(pxy) * 2 - 0.5
                pwh = (self.sigmoid(pwh) * 2) ** 2 * anchors[i]
                pbox = self.cat((pxy, pwh))
                iou = bbox_iou(pbox, tbox[i], CIoU=True)
                if len(iou.shape) > 1:
                    iou = iou.squeeze()
                lbox += (1.0 - iou).mean()

                # Objectness
                iou = self.clamp(iou, Tensor(0.0), Tensor(float('inf')))
                if self.gr < 1:
                    iou = (1.0 - self.gr) + self.gr * iou
                
                # Set tobj using numpy indexing
                tobj_np = tobj.asnumpy()
                tobj_np[b_np, a_np, gj_np, gi_np] = iou.asnumpy()
                tobj = Tensor(tobj_np, dtype=mstype.float32)

                # Classification
                if self.nc > 1:
                    t = self.zeros_like(pcls) + self.cn
                    # Set positive class targets
                    t_np = t.asnumpy()
                    tcls_np = tcls[i].asnumpy()
                    for idx in range(n):
                        t_np[idx, tcls_np[idx]] = self.cp
                    t = Tensor(t_np, dtype=mstype.float32)
                    lcls += self.BCEcls(pcls, t)

            # Objectness loss
            # Extract objectness predictions: (bs, na, ny, nx)
            pobj = pi[..., 4]  # Should be (bs, na, ny, nx)
            # Ensure shapes match
            if pobj.shape != tobj.shape:
                # Debug: print shapes
                print(f"Warning: pobj shape {pobj.shape} != tobj shape {tobj.shape}")
                # Try to reshape if needed
                if len(pobj.shape) == 3 and len(tobj.shape) == 4:
                    # pobj might be (bs, na*ny, nx) or similar
                    pobj = self.reshape(pobj, tobj.shape)
            obji = self.BCEobj(pobj, tobj)
            lobj += obji * self.balance[i]

        lbox *= self.hyp["box"]
        lobj *= self.hyp["obj"]
        lcls *= self.hyp["cls"]
        bs = tobj.shape[0]

        # Concatenate loss items - use axis=0 for 1D tensors
        loss_items = ops.Stack(axis=0)((lbox, lobj, lcls))
        return (lbox + lobj + lcls) * bs, loss_items

    def build_targets(self, p, targets):
        """Prepares model targets from input targets - simplified version."""
        na, nt = self.na, targets.shape[0]
        tcls, tbox, indices, anch = [], [], [], []
        gain = self.ones((7,), mstype.float32)
        
        # Create anchor indices
        ai_np = np.arange(na, dtype=np.float32).reshape(na, 1)
        ai_np = np.tile(ai_np, (1, nt))
        ai = Tensor(ai_np, dtype=mstype.float32)
        
        # Append anchor indices to targets
        targets_expanded = targets.asnumpy()
        targets_expanded = np.tile(targets_expanded, (na, 1, 1))
        ai_expanded = ai_np[..., None]
        targets_with_ai = np.concatenate([targets_expanded, ai_expanded], axis=-1)
        targets_tensor = Tensor(targets_with_ai, dtype=mstype.float32)

        g = 0.5  # bias
        off = Tensor([
            [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]
        ], dtype=mstype.float32) * g

        for i in range(self.nl):
            anchors = self.anchors[i]
            shape = p[i].shape
            gain_np = gain.asnumpy()
            gain_np[2:6] = [shape[3], shape[2], shape[3], shape[2]]
            gain = Tensor(gain_np, dtype=mstype.float32)

            # Match targets to anchors
            t = targets_tensor * gain
            if nt > 0:
                # Matches - simplified matching
                t_np = t.asnumpy()
                anchors_np = anchors.asnumpy()
                r = t_np[:, :, 4:6] / anchors_np[:, None, :]
                r_max = np.maximum(r, 1 / r)
                r_max = np.max(r_max, axis=2)
                j = r_max < self.hyp["anchor_t"]
                t = Tensor(t_np[j], dtype=mstype.float32)
                
                if t.shape[0] > 0:
                    # Offsets - simplified
                    gxy = t[:, 2:4]
                    gxy_np = gxy.asnumpy()
                    gxi_np = gain_np[2:4] - gxy_np
                    
                    # Simple offset selection
                    j_mask = np.ones((t.shape[0],), dtype=bool)
                    offsets_np = np.zeros((t.shape[0], 2), dtype=np.float32)
                else:
                    j_mask = np.array([], dtype=bool)
                    offsets_np = np.zeros((0, 2), dtype=np.float32)
            else:
                t = targets_tensor[0:1]
                offsets_np = np.zeros((1, 2), dtype=np.float32)
                j_mask = np.array([True])

            if t.shape[0] > 0:
                # Define
                t_np = t.asnumpy()
                bc = t_np[:, 0:2]
                gxy = t_np[:, 2:4] - offsets_np
                gwh = t_np[:, 4:6]
                a = t_np[:, 6:7].astype(np.int64)
                
                b = bc[:, 0].astype(np.int64)
                c = bc[:, 1].astype(np.int64)
                gij = gxy.astype(np.int64)
                gi = np.clip(gij[:, 0], 0, shape[3] - 1)
                gj = np.clip(gij[:, 1], 0, shape[2] - 1)
                a = a.flatten()

                # Append
                indices.append((
                    Tensor(b, dtype=mstype.int32),
                    Tensor(a, dtype=mstype.int32),
                    Tensor(gj, dtype=mstype.int32),
                    Tensor(gi, dtype=mstype.int32)
                ))
                # tbox should be (n, 4): [gxy - gij, gwh]
                gxy_gij = gxy - gij  # (n, 2)
                tbox_np = np.concatenate([gxy_gij, gwh], axis=1)  # (n, 4)
                tbox.append(Tensor(tbox_np, dtype=mstype.float32))
                anch.append(Tensor(anchors.asnumpy()[a], dtype=mstype.float32))
                tcls.append(Tensor(c, dtype=mstype.int32))
            else:
                # Empty targets
                indices.append((
                    Tensor([], dtype=mstype.int32),
                    Tensor([], dtype=mstype.int32),
                    Tensor([], dtype=mstype.int32),
                    Tensor([], dtype=mstype.int32)
                ))
                tbox.append(Tensor(np.zeros((0, 2), dtype=np.float32), dtype=mstype.float32))
                anch.append(Tensor(np.zeros((0, 2), dtype=np.float32), dtype=mstype.float32))
                tcls.append(Tensor([], dtype=mstype.int32))

        return tcls, tbox, indices, anch
