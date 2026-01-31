#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MindSpore 版 YOLOv5 模型验证脚本（无 PyTorch 依赖）。
仅使用 MindSpore + NumPy，在 runs/train_ms 得到的 .ckpt 上运行验证，
生成与 runs/train/exp2 相同格式的结果：results.png、confusion_matrix.png、F1/PR/P/R_curve.png。
"""

import argparse
import os
import warnings
from pathlib import Path

import mindspore as ms
import numpy as np
import yaml
from mindspore import Tensor, context
from mindspore.common import dtype as mstype
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[0]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 仅 MindSpore + NumPy 相关导入，不导入 torch / utils.general / utils.metrics / utils.dataloaders
from models_ms.yolo import Model as YOLOModel
from utils_ms.dataloaders import LoadImagesAndLabels

# 绘图与指标：本地实现，避免 utils 里的 torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sn

# NumPy 2.0
trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


# ---------- 工具函数（无 torch）----------
def _check_yaml(path):
    p = Path(path)
    if p.suffix.lower() in (".yaml", ".yml") and p.exists():
        return str(p.resolve())
    return str(path)


def _check_dataset(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    path = Path(data.get("path", ""))
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    for k in ("train", "val"):
        v = data.get(k, "")
        if v and not Path(v).is_absolute():
            data[k] = str(path / v)
    data["path"] = str(path)
    return data


def _increment_path(path, exist_ok=False):
    path = Path(path)
    if path.exists() and not exist_ok:
        for n in range(2, 9999):
            p = path.parent / f"{path.name}{n}"
            if not p.exists():
                path = p
                break
    return path


def _xywh2xyxy(x):
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def _clip_boxes(boxes, shape):
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])


def _scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    boxes = np.asarray(boxes, dtype=np.float64)
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    _clip_boxes(boxes, img0_shape)
    return boxes


def _box_iou_np(box1, box2, eps=1e-7):
    """box1 (N,4), box2 (M,4) xyxy -> (N,M)."""
    a1, a2 = box1[:, None, :2], box1[:, None, 2:]
    b1, b2 = box2[None, :, :2], box2[None, :, 2:]
    inter = (np.minimum(a2, b2) - np.maximum(a1, b1)).clip(0)
    inter = inter.prod(2)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + eps)


def _nms_single(boxes_xyxy, scores, iou_thres):
    """Single-image NMS; boxes (n,4), scores (n,). Returns indices to keep."""
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        iou = _box_iou_np(boxes_xyxy[i : i + 1], boxes_xyxy[order[1:]])[0]
        mask = iou <= iou_thres
        order = order[1:][mask]
    return np.array(keep, dtype=np.int64)


def _non_max_suppression_np(prediction, conf_thres=0.25, iou_thres=0.45, max_det=300):
    """
    prediction: (bs, num_boxes, 5+nc) numpy, xywh + obj_conf + class_scores.
    Returns: list of (n, 6) numpy [xyxy, conf, cls] per image.
    """
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    pred = np.asarray(prediction, dtype=np.float32)
    bs, nc = pred.shape[0], pred.shape[2] - 5
    out = []
    for xi in range(bs):
        x = pred[xi]
        x = x[x[:, 4] > conf_thres]
        if x.size == 0:
            out.append(np.zeros((0, 6), dtype=np.float32))
            continue
        x[:, 5 : 5 + nc] *= x[:, 4:5]
        conf = x[:, 5 : 5 + nc].max(1)
        j = x[:, 5 : 5 + nc].argmax(1)
        box = _xywh2xyxy(x[:, :4])
        x = np.concatenate([box, conf[:, None], j[:, None].astype(np.float32)], axis=1)
        x = x[conf > conf_thres]
        if x.size == 0:
            out.append(np.zeros((0, 6), dtype=np.float32))
            continue
        x = x[np.argsort(-x[:, 4])[:max_det]]
        keep = _nms_single(x[:, :4], x[:, 4], iou_thres)
        out.append(x[keep])
    return out


def _process_batch_np(detections, labels, iouv):
    """detections (N,6), labels (M,5) [cls,x1,y1,x2,y2], iouv (K,) -> correct (N,K) bool."""
    correct = np.zeros((detections.shape[0], iouv.size), dtype=bool)
    if detections.shape[0] == 0:
        return correct
    iou = _box_iou_np(labels[:, 1:5], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(iouv.size):
        matches = np.where((iou >= iouv[i]) & correct_class)
        if matches[0].size > 0:
            m = np.stack([matches[0], matches[1], iou[matches[0], matches[1]]], axis=1)
            if m.shape[0] > 1:
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


# ---------- 混淆矩阵（纯 NumPy）----------
class _ConfusionMatrixNumpy:
    def __init__(self, nc, conf=0.25, iou_thres=0.45):
        self.matrix = np.zeros((nc + 1, nc + 1))
        self.nc = nc
        self.conf = conf
        self.iou_thres = iou_thres

    def process_batch(self, detections, labels):
        if detections is None:
            for gc in labels[:, 0].astype(int):
                self.matrix[self.nc, gc] += 1
            return
        detections = np.asarray(detections)
        labels = np.asarray(labels)
        detections = detections[detections[:, 4] > self.conf]
        if detections.size == 0:
            for gc in labels[:, 0].astype(int):
                self.matrix[self.nc, gc] += 1
            return
        gt_classes = labels[:, 0].astype(int)
        det_classes = detections[:, 5].astype(int)
        iou = _box_iou_np(labels[:, 1:5], detections[:, :4])
        n = iou.shape[0] > 0 and iou.shape[1] > 0
        matches = np.zeros((0, 3))
        if n:
            r, c = np.where(iou > self.iou_thres)
            if r.size > 0:
                matches = np.stack([r, c, iou[r, c]], axis=1)
                if matches.shape[0] > 1:
                    matches = matches[matches[:, 2].argsort()[::-1]]
                    matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                    matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        for i, gc in enumerate(gt_classes):
            j = matches[:, 0] == i
            if n and np.sum(j) == 1:
                self.matrix[det_classes[matches[j, 1].astype(int)[0]], gc] += 1
            else:
                self.matrix[self.nc, gc] += 1
        if n and matches.shape[0] > 0:
            for i in range(detections.shape[0]):
                if not np.any(matches[:, 1] == i):
                    self.matrix[det_classes[i], self.nc] += 1

    def plot(self, normalize=True, save_dir="", names=()):
        save_dir = Path(save_dir)
        array = self.matrix / ((self.matrix.sum(0).reshape(1, -1) + 1e-9) if normalize else 1)
        array[array < 0.005] = np.nan
        fig, ax = plt.subplots(1, 1, figsize=(12, 9), tight_layout=True)
        nn = len(names)
        sn.set(font_scale=1.0 if self.nc < 50 else 0.8)
        ticklabels = ([*names, "background"]) if (0 < nn < 99 and nn == self.nc) else "auto"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sn.heatmap(
                array, ax=ax, annot=self.nc < 30, annot_kws={"size": 8},
                cmap="Blues", fmt=".2f", square=True, vmin=0.0,
                xticklabels=ticklabels, yticklabels=ticklabels,
            ).set_facecolor((1, 1, 1))
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title("Confusion Matrix")
        fig.savefig(save_dir / "confusion_matrix.png", dpi=250)
        plt.close(fig)


# ---------- AP 与曲线（纯 NumPy，与 utils.metrics 逻辑一致）----------
def _smooth(y, f=0.05):
    nf = max(1, round(len(y) * f * 2) // 2 + 1)
    p = np.ones(nf // 2)
    yp = np.concatenate([p * y[0], y, p * y[-1]])
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def _compute_ap(recall, precision):
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    ap = trapezoid(np.interp(x, mrec, mpre), x)
    return ap, mpre, mrec


def _ap_per_class_np(tp, conf, pred_cls, target_cls, plot=False, save_dir=".", names=(), eps=1e-16):
    save_dir = Path(save_dir)
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    px = np.linspace(0, 1, 1000)
    py = []
    ap = np.zeros((nc, tp.shape[1]))
    p = np.zeros((nc, 1000))
    r = np.zeros((nc, 1000))
    for ci, c in enumerate(unique_classes):
        idx = pred_cls == c
        n_l, n_p = nt[ci], idx.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[idx]).cumsum(0)
        tpc = tp[idx].cumsum(0)
        recall = tpc / (n_l + eps)
        r[ci] = np.interp(-px, -conf[idx], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p[ci] = np.interp(-px, -conf[idx], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j], mpre, mrec = _compute_ap(recall[:, j], precision[:, j])
            if plot and j == 0:
                py.append(np.interp(px, mrec, mpre))
    f1 = 2 * p * r / (p + r + eps)
    names_list = [names.get(int(k), str(k)) for k in unique_classes]
    names_dict = dict(enumerate(names_list))
    if plot and py:
        py_arr = np.stack(py, axis=1)
        fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)
        if 0 < len(names_list) < 21:
            for i, y in enumerate(py_arr.T):
                ax.plot(px, y, linewidth=1, label=f"{names_list[i]} {ap[i, 0]:.3f}")
        else:
            ax.plot(px, py_arr, linewidth=1, color="grey")
        ax.plot(px, py_arr.mean(1), linewidth=3, color="blue", label=f"all classes {ap[:, 0].mean():.3f} mAP@0.5")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left"); ax.set_title("Precision-Recall Curve")
        fig.savefig(save_dir / "PR_curve.png", dpi=250); plt.close(fig)
        for sx, sy, ylabel, fname in [
            (px, f1, "F1", "F1_curve.png"),
            (px, p, "Precision", "P_curve.png"),
            (px, r, "Recall", "R_curve.png"),
        ]:
            fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)
            if 0 < len(names_list) < 21:
                for i, y in enumerate(sy):
                    ax.plot(sx, y, linewidth=1, label=names_list[i])
            else:
                ax.plot(sx, sy.T, linewidth=1, color="grey")
            y_smooth = _smooth(sy.mean(0), 0.05)
            ax.plot(sx, y_smooth, linewidth=3, color="blue", label=f"all classes {y_smooth.max():.2f} at {sx[y_smooth.argmax()]:.3f}")
            ax.set_xlabel("Confidence"); ax.set_ylabel(ylabel); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left"); ax.set_title(f"{ylabel}-Confidence Curve")
            fig.savefig(save_dir / fname, dpi=250); plt.close(fig)
    i = _smooth(f1.mean(0), 0.1).argmax()
    p, r, f1 = p[:, i], r[:, i], f1[:, i]
    tp_out = (r * nt).round()
    fp_out = (tp_out / (p + eps) - tp_out).round()
    return tp_out, fp_out, p, r, f1, ap, unique_classes.astype(int)


def _plot_results_csv(csv_path):
    """从 results.csv 绘制 results.png（不依赖 utils.plots 的 torch）。"""
    save_dir = Path(csv_path).parent
    files = list(save_dir.glob("results*.csv"))
    if not files:
        return
    try:
        data = pd.read_csv(files[0])
        s = [x.strip() for x in data.columns]
        x = data.values[:, 0]
        fig, ax = plt.subplots(2, 5, figsize=(12, 6), tight_layout=True)
        ax = ax.ravel()
        for i, j in enumerate([1, 2, 3, 4, 5, 8, 9, 10, 6, 7]):
            if j >= data.values.shape[1]:
                continue
            y = data.values[:, j].astype(float)
            ax[i].plot(x, y, marker=".", label=files[0].stem, linewidth=2, markersize=8)
            if len(y) > 1:
                try:
                    from scipy.ndimage import gaussian_filter1d
                    ax[i].plot(x, gaussian_filter1d(y, sigma=min(3, max(1, len(y)//3))), ":", label="smooth", linewidth=2)
                except Exception:
                    pass
            ax[i].set_title(s[j], fontsize=12)
        ax[1].legend()
        fig.savefig(save_dir / "results.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: plot_results error: {e}")


# ---------- 主验证逻辑 ----------
def run(
    weights,
    data,
    cfg="models/yolov5s.yaml",
    hyp="data/hyps/hyp.scratch-low.yaml",
    batch_size=32,
    imgsz=640,
    conf_thres=0.001,
    iou_thres=0.6,
    max_det=300,
    project=ROOT / "runs/train_ms",
    name="exp",
    exist_ok=False,
    device="CPU",
    single_cls=False,
    plots=True,
    verbose=False,
):
    data_path = _check_yaml(data)
    data_dict = _check_dataset(data_path)
    nc = int(data_dict.get("nc", 80))
    names = data_dict.get("names", {i: f"class{i}" for i in range(nc)})
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))

    context.set_context(mode=context.PYNATIVE_MODE, device_target=device)
    hyp_path = str(ROOT / hyp) if not os.path.isabs(hyp) else hyp
    with open(hyp_path, "r", encoding="utf-8") as f:
        hyp_dict = yaml.safe_load(f)
    anchors = hyp_dict.get("anchors")
    if anchors is None:
        anchors = [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]]
    cfg_path = str(ROOT / cfg) if not os.path.isabs(cfg) else cfg
    model = YOLOModel(cfg_path, ch=3, nc=nc, anchors=anchors)
    model.nc = nc
    model.names = names
    model.model[-1].training = False

    weights = str(ROOT / weights) if not os.path.isabs(weights) else weights
    ckpt = ms.load_checkpoint(weights)
    ms.load_param_into_net(model, ckpt)
    model.set_train(False)

    save_dir = _increment_path(Path(project) / name, exist_ok=exist_ok)
    save_dir.mkdir(parents=True, exist_ok=True)

    val_path = data_dict.get("val", "")
    if not val_path or not Path(val_path).exists():
        raise FileNotFoundError(f"Validation path not found: {val_path}")
    # 与 val.py 一致：验证集 dataset；逐张推理避免 CPU OOM
    dataset = LoadImagesAndLabels(
        path=val_path,
        img_size=imgsz,
        batch_size=1,
        augment=False,
        hyp=hyp_dict,
        single_cls=single_cls,
        stride=32,
        prefix="val: ",
    )
    iouv = np.linspace(0.5, 0.95, 10)
    niou = iouv.size
    confusion_matrix = _ConfusionMatrixNumpy(nc=nc, conf=0.25, iou_thres=0.45)
    stats = []
    seen = 0

    print(f"Validating MindSpore model: {weights} (one image at a time)")
    for idx in tqdm(range(len(dataset)), desc="Val"):
        im, labels, path, shape_orig = dataset[idx]
        h, w = im.shape[1], im.shape[2]
        im_batch = np.expand_dims(im, axis=0).astype(np.float32)
        im_ms = Tensor(im_batch, dtype=mstype.float32)
        labels = labels.copy()
        labels[:, 2:] *= np.array([w, h, w, h], dtype=np.float32)

        pred_ms = model(im_ms)
        if isinstance(pred_ms, (list, tuple)):
            pred_ms = pred_ms[0]
        pred_np = pred_ms.asnumpy()
        preds = _non_max_suppression_np(pred_np, conf_thres=conf_thres, iou_thres=iou_thres, max_det=max_det)
        pred = preds[0]

        labels_i = labels[labels[:, 0] == 0, 1:]
        nl, npr = labels_i.shape[0], pred.shape[0]
        correct = np.zeros((npr, niou), dtype=bool)
        seen += 1

        if npr == 0:
            stats.append((correct, np.zeros(0), np.zeros(0), labels_i[:, 0]))
            if nl and plots:
                confusion_matrix.process_batch(None, labels_i)
            continue

        gain = min(h / shape_orig[0], w / shape_orig[1])
        pad = (w - shape_orig[1] * gain) / 2, (h - shape_orig[0] * gain) / 2
        ratio_pad = ((gain, gain), pad)
        predn = pred.copy()
        _scale_boxes((h, w), predn[:, :4], shape_orig, ratio_pad)
        if single_cls:
            predn[:, 5] = 0
        if nl:
            tbox = _xywh2xyxy(labels_i[:, 1:5])
            _scale_boxes((h, w), tbox, shape_orig, ratio_pad)
            labelsn = np.concatenate([labels_i[:, 0:1], tbox], axis=1)
            correct = _process_batch_np(predn, labelsn, iouv)
            if plots:
                confusion_matrix.process_batch(predn, labelsn)
        stats.append((correct, pred[:, 4], pred[:, 5], labels_i[:, 0]))

    if not stats:
        mp = mr = map50 = map_val = 0.0
        nt = np.zeros(nc)
        ap_class = np.array([])
    else:
        correct_all = np.concatenate([s[0] for s in stats])
        conf_all = np.concatenate([s[1] for s in stats])
        pcls_all = np.concatenate([s[2] for s in stats])
        tcls_all = np.concatenate([s[3] for s in stats])
        if correct_all.size > 0 and correct_all.any():
            tp, fp, p, r, f1, ap, ap_class = _ap_per_class_np(
                correct_all, conf_all, pcls_all, tcls_all, plot=plots, save_dir=save_dir, names=names
            )
            ap50, ap = ap[:, 0], ap.mean(1)
            mp, mr, map50, map_val = p.mean(), r.mean(), ap50.mean(), ap.mean()
        else:
            mp = mr = map50 = map_val = 0.0
            ap_class = np.array([])
        nt = np.bincount(tcls_all.astype(int), minlength=nc) if tcls_all.size else np.zeros(nc)

    pf = "%22s" + "%11i" * 2 + "%11.3g" * 4
    print(pf % ("all", seen, int(nt.sum()), mp, mr, map50, map_val))
    if verbose and nc > 1 and ap_class.size > 0:
        tp, fp, p, r, f1, ap, _ = _ap_per_class_np(
            correct_all, conf_all, pcls_all, tcls_all, plot=False, names=names
        )
        ap50, ap = ap[:, 0], ap.mean(1)
        for i, c in enumerate(ap_class):
            print(pf % (names.get(int(c), str(c)), seen, int(nt[c]), p[i], r[i], ap50[i], ap[i]))

    if plots:
        confusion_matrix.plot(save_dir=save_dir, names=list(names.values()))

    header = "epoch,train/box_loss,train/obj_loss,train/cls_loss,metrics/precision,metrics/recall,metrics/mAP_0.5,metrics/mAP_0.5:0.95,val/box_loss,val/obj_loss,val/cls_loss,x/lr0,x/lr1,x/lr2"
    row0 = f"0,0,0,0,{mp:.5g},{mr:.5g},{map50:.5g},{map_val:.5g},0,0,0,0,0,0"
    row1 = f"1,0,0,0,{mp:.5g},{mr:.5g},{map50:.5g},{map_val:.5g},0,0,0,0,0,0"
    csv_path = save_dir / "results.csv"
    with open(csv_path, "w") as f:
        f.write(header + "\n" + row0 + "\n" + row1 + "\n")
    _plot_results_csv(csv_path)
    print(f"Results saved to {save_dir}")
    return (mp, mr, map50, map_val)


def parse_opt():
    parser = argparse.ArgumentParser(description="Validate MindSpore YOLOv5 (.ckpt) - no PyTorch")
    parser.add_argument("--weights", type=str, default=ROOT / "runs/train_ms/exp/weights/epoch_1.ckpt", help=".ckpt path")
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="dataset.yaml path")
    parser.add_argument("--cfg", type=str, default="models/yolov5s.yaml", help="model.yaml path")
    parser.add_argument("--hyp", type=str, default="data/hyps/hyp.scratch-low.yaml", help="hyperparameters path")
    parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    parser.add_argument("--imgsz", "--img", type=int, default=640, help="inference size")
    parser.add_argument("--conf-thres", type=float, default=0.001, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.6, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=300, help="max detections per image")
    parser.add_argument("--project", default=ROOT / "runs/train_ms", help="save to project/name")
    parser.add_argument("--name", default="exp", help="save to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="overwrite existing dir")
    parser.add_argument("--device", type=str, default="CPU", help="MindSpore device: CPU, GPU, Ascend")
    parser.add_argument("--single-cls", action="store_true", help="treat as single-class")
    parser.add_argument("--no-plots", action="store_true", help="disable saving plots")
    parser.add_argument("--verbose", action="store_true", help="report mAP per class")
    opt = parser.parse_args()
    return opt


if __name__ == "__main__":
    opt = parse_opt()
    opt.data = _check_yaml(opt.data)
    run(
        weights=opt.weights,
        data=opt.data,
        cfg=opt.cfg,
        hyp=opt.hyp,
        batch_size=opt.batch_size,
        imgsz=opt.imgsz,
        conf_thres=opt.conf_thres,
        iou_thres=opt.iou_thres,
        max_det=opt.max_det,
        project=opt.project,
        name=opt.name,
        exist_ok=opt.exist_ok,
        device=opt.device,
        single_cls=opt.single_cls,
        plots=not opt.no_plots,
        verbose=opt.verbose,
    )
