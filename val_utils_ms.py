#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MindSpore 验证工具：纯 NumPy 指标与绘图，供 train_ms 训练结束后调用（无 PyTorch）。"""

import gc
import warnings
from pathlib import Path

import numpy as np
import mindspore as ms
from mindspore import Tensor
from mindspore.common import dtype as mstype

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sn
except ImportError:
    plt = None
    pd = None
    sn = None

trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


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
    a1, a2 = box1[:, None, :2], box1[:, None, 2:]
    b1, b2 = box2[None, :, :2], box2[None, :, 2:]
    inter = (np.minimum(a2, b2) - np.maximum(a1, b1)).clip(0)
    inter = inter.prod(2)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + eps)


def _nms_single(boxes_xyxy, scores, iou_thres):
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
        if plt is None or sn is None:
            return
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
    if plot and py and plt is not None:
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
    if pd is None or plt is None:
        return
    save_dir = Path(csv_path).parent
    files = list(save_dir.glob("results*.csv"))
    if not files:
        return
    try:
        data = pd.read_csv(files[0])
        s = [x.strip() for x in data.columns]
        x = np.asarray(data.values[:, 0], dtype=np.float64)
        x = np.round(x).astype(int)
        fig, ax = plt.subplots(2, 5, figsize=(12, 6), tight_layout=True)
        ax = ax.ravel()
        for i, j in enumerate([1, 2, 3, 4, 5, 8, 9, 10, 6, 7]):
            if j >= data.values.shape[1]:
                continue
            y = np.asarray(data.values[:, j], dtype=np.float64)
            ax[i].plot(x, y, marker=".", label=files[0].stem, linewidth=2, markersize=8)
            if len(y) > 1 and np.isfinite(y).any():
                try:
                    from scipy.ndimage import gaussian_filter1d
                    y_smooth = np.nan_to_num(y, nan=np.nanmean(y[np.isfinite(y)]) if np.isfinite(y).any() else 0)
                    ax[i].plot(x, gaussian_filter1d(y_smooth, sigma=min(3, max(1, len(y)//3))), ":", label="smooth", linewidth=2)
                except Exception:
                    pass
            ax[i].set_title(s[j], fontsize=12)
            ax[i].set_xlabel("epoch")
            ax[i].set_xticks(x)
            ax[i].set_xticklabels(x.astype(int))
        ax[1].legend()
        fig.savefig(save_dir / "results.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: plot_results error: {e}")


def run_validation(
    model,
    data_dict,
    save_dir,
    imgsz=640,
    batch_size=32,
    conf_thres=0.001,
    iou_thres=0.6,
    max_det=300,
    single_cls=False,
    plots=True,
    save_results_csv=True,
    compute_loss_fn=None,
):
    """
    使用当前训练好的 MindSpore 模型在验证集上跑验证。
    save_results_csv=False 时只返回指标，不写 results.csv、不画 results.png。
    compute_loss_fn(model, imgs_tensor, targets_tensor) -> (loss, [box, obj, cls]) 可选，用于计算 val loss。
    返回 (mp, mr, map50, map_val) 或 (mp, mr, map50, map_val, val_box, val_obj, val_cls)。
    """
    from utils_ms.dataloaders import LoadImagesAndLabels

    nc = int(data_dict.get("nc", 80))
    names = data_dict.get("names", {i: f"class{i}" for i in range(nc)})
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    val_path = data_dict.get("val", "")
    if not val_path or not Path(val_path).exists():
        print("[WARN] No validation path, skip validation.")
        if compute_loss_fn:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return (0.0, 0.0, 0.0, 0.0)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.model[-1].training = False
    model.set_train(False)
    hyp = data_dict.get("hyp") or {}
    if not isinstance(hyp, dict):
        hyp = {}

    # 与 val.py 一致：验证集 dataset，pad=0.5, rect=False 时每张图 letterbox 到 imgsz
    dataset = LoadImagesAndLabels(
        path=val_path,
        img_size=imgsz,
        batch_size=1,
        augment=False,
        hyp=hyp,
        single_cls=single_cls,
        stride=32,
        prefix="val: ",
    )
    iouv = np.linspace(0.5, 0.95, 10)
    niou = iouv.size
    confusion_matrix = _ConfusionMatrixNumpy(nc=nc, conf=0.25, iou_thres=0.45)
    stats = []
    seen = 0
    val_loss_sum = [0.0, 0.0, 0.0]
    val_batches = 0

    # 与 val.py 一致：逐张推理，避免 MindSpore CPU 内存不足（每次只对 batch=1 做前向）
    print("\n[INFO] Running validation (one image at a time to avoid OOM)...")
    try:
        ms.ms_memory_recycle()
    except Exception:
        pass
    gc.collect()
    for idx in range(len(dataset)):
        im, labels, path, shape_orig = dataset[idx]
        # im (C,H,W), 增加 batch 维 -> (1,C,H,W)
        h, w = im.shape[1], im.shape[2]
        im_batch = np.expand_dims(im, axis=0).astype(np.float32)
        im_ms = Tensor(im_batch, dtype=mstype.float32)
        # 与 val.py 一致：labels 先换算到像素 (letterbox 空间)
        labels = labels.copy()
        labels[:, 2:] *= np.array([w, h, w, h], dtype=np.float32)

        if compute_loss_fn:
            try:
                tgt = Tensor(labels.astype(np.float32), dtype=mstype.float32)
                loss, loss_items = compute_loss_fn(model, im_ms, tgt)
                loss_items_np = [float(x.asnumpy().item() if x.size == 1 else x.asnumpy()[0]) for x in loss_items]
                for k in range(3):
                    val_loss_sum[k] += loss_items_np[k]
                val_batches += 1
            except Exception:
                pass

        model.model[-1].training = False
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
            del im_ms, pred_ms, pred_np, preds
            if (idx + 1) % 10 == 0:
                gc.collect()
                try:
                    ms.ms_memory_recycle()
                except Exception:
                    pass
            continue

        # 与 val.py scale_boxes 一致：从 letterbox 坐标还原到原图坐标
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

        # 及时释放大张量，减轻 CPU 内存压力
        del im_ms, pred_ms, pred_np, preds
        if (idx + 1) % 10 == 0:
            gc.collect()
            try:
                ms.ms_memory_recycle()
            except Exception:
                pass

    if not stats:
        mp = mr = map50 = map_val = 0.0
        nt = np.zeros(nc)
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
        nt = np.bincount(tcls_all.astype(int), minlength=nc) if tcls_all.size else np.zeros(nc)

    pf = "%22s" + "%11i" * 2 + "%11.3g" * 4
    print(pf % ("all", seen, int(nt.sum()), mp, mr, map50, map_val))
    if nt.sum() == 0:
        print("[WARN] No labels found in val set, cannot compute metrics without labels.")

    if plots:
        confusion_matrix.plot(save_dir=save_dir, names=list(names.values()))

    if save_results_csv:
        header = "epoch,train/box_loss,train/obj_loss,train/cls_loss,metrics/precision,metrics/recall,metrics/mAP_0.5,metrics/mAP_0.5:0.95,val/box_loss,val/obj_loss,val/cls_loss,x/lr0,x/lr1,x/lr2"
        vbox = val_loss_sum[0] / val_batches if val_batches else 0.0
        vobj = val_loss_sum[1] / val_batches if val_batches else 0.0
        vcls = val_loss_sum[2] / val_batches if val_batches else 0.0
        row0 = f"0,0,0,0,{mp:.5g},{mr:.5g},{map50:.5g},{map_val:.5g},{vbox:.5g},{vobj:.5g},{vcls:.5g},0,0,0"
        row1 = f"1,0,0,0,{mp:.5g},{mr:.5g},{map50:.5g},{map_val:.5g},{vbox:.5g},{vobj:.5g},{vcls:.5g},0,0,0"
        csv_path = save_dir / "results.csv"
        with open(csv_path, "w") as f:
            f.write(header + "\n" + row0 + "\n" + row1 + "\n")
        _plot_results_csv(csv_path)
    print(f"[INFO] Validation results saved to {save_dir}")
    if compute_loss_fn and val_batches > 0:
        vbox = val_loss_sum[0] / val_batches
        vobj = val_loss_sum[1] / val_batches
        vcls = val_loss_sum[2] / val_batches
        return (mp, mr, map50, map_val, vbox, vobj, vcls)
    return (mp, mr, map50, map_val, 0.0, 0.0, 0.0)
