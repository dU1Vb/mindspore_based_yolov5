#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MindSpore版本的YOLOv5训练脚本 - 简化版用于调试"""

import argparse
import gc
import os
import sys
import yaml
from pathlib import Path

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context, Model, LossMonitor, TimeMonitor
from mindspore.common import dtype as mstype
import numpy as np

# 添加路径
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from models_ms.yolo import Model as YOLOModel
from utils_ms.loss import ComputeLoss
from utils_ms.dataloaders import create_dataloader_ms
from val_utils_ms import run_validation, _plot_results_csv


def fitness(x):
    """与 train.py 一致：用 P, R, mAP@0.5, mAP@0.5:0.95 的加权和作为 fitness。"""
    w = [0.0, 0.0, 0.1, 0.9]
    return (np.array(x, dtype=np.float64).reshape(1, -1)[:, :4] * w).sum(1).item()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='models/yolov5s.yaml', help='model.yaml path')
    parser.add_argument('--data', type=str, default='data/coco128.yaml', help='dataset.yaml path')
    parser.add_argument('--hyp', type=str, default='data/hyps/hyp.scratch-low.yaml', help='hyperparameters path')
    parser.add_argument('--epochs', type=int, default=1, help='total training epochs')
    parser.add_argument('--batch-size', type=int, default=2, help='total batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='train, val image size (pixels)')
    parser.add_argument('--device', type=str, default='CPU', help='device target: CPU, GPU, Ascend')
    parser.add_argument('--project', type=str, default='runs/train_ms', help='save to project/name')
    parser.add_argument('--name', type=str, default='exp', help='save to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok')
    parser.add_argument('--nosave', action='store_true', help='only save final checkpoint (last and best)')
    parser.add_argument('--val-batch-size', type=int, default=1, help='validation batch size (smaller to avoid OOM)')
    return parser.parse_args()


def check_dataset(data_yaml):
    """检查并解析数据集YAML文件"""
    ROOT = Path(__file__).parent
    
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    # 解析路径
    path = Path(data.get('path', ''))
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    
    # 解析train和val路径
    train_path = data.get('train', '')
    val_path = data.get('val', '')
    
    if train_path:
        if not Path(train_path).is_absolute():
            train_path = str(path / train_path)
        else:
            train_path = str(Path(train_path).resolve())
    
    if val_path:
        if not Path(val_path).is_absolute():
            val_path = str(path / val_path)
        else:
            val_path = str(Path(val_path).resolve())
    
    # 检查路径是否存在
    if train_path and not Path(train_path).exists():
        raise FileNotFoundError(f"Training path not found: {train_path}")
    if val_path and not Path(val_path).exists():
        raise FileNotFoundError(f"Validation path not found: {val_path}")
    
    data['train'] = train_path
    data['val'] = val_path
    data['path'] = str(path)
    
    return data


class YOLOLossCell(nn.Cell):
    """YOLO损失网络"""
    
    def __init__(self, network, loss_fn):
        super().__init__()
        self.network = network
        self.loss_fn = loss_fn
        
    def construct(self, imgs, targets):
        """前向传播并计算损失"""
        # 设置模型为训练模式
        self.network.model[-1].training = True
        pred = self.network(imgs)
        loss, loss_items = self.loss_fn(pred, targets)
        return loss, loss_items


def train(opt):
    """训练函数"""
    print("="*60)
    print("YOLOv5 MindSpore Training")
    print("="*60)
    
    # 设置MindSpore上下文
    context.set_context(mode=context.PYNATIVE_MODE, device_target=opt.device)
    print(f"[INFO] Using device: {opt.device}")
    
    # 加载超参数
    with open(opt.hyp, 'r', encoding='utf-8') as f:
        hyp = yaml.safe_load(f)
    print(f"[INFO] Hyperparameters loaded from {opt.hyp}")
    
    # 加载并检查数据集配置
    print(f"[INFO] Loading dataset from {opt.data}...")
    data_dict = check_dataset(opt.data)
    nc = int(data_dict.get('nc', 80))
    train_path = data_dict.get('train', '')
    val_path = data_dict.get('val', '')
    print(f"[INFO] Number of classes: {nc}")
    print(f"[INFO] Training path: {train_path}")
    if val_path:
        print(f"[INFO] Validation path: {val_path}")
    
    # 创建模型
    print(f"\n[INFO] Creating model from {opt.cfg}...")
    model = YOLOModel(opt.cfg, ch=3, nc=nc, anchors=hyp.get("anchors"))
    
    # 设置超参数
    model.hyp = hyp
    model.nc = nc
    model.names = data_dict.get('names', {i: f'class{i}' for i in range(nc)})
    
    # 创建损失函数
    print("[INFO] Creating loss function...")
    loss_fn = ComputeLoss(model, autobalance=False)
    
    # 创建损失网络
    loss_net = YOLOLossCell(model, loss_fn)
    
    # 创建优化器
    print("[INFO] Creating optimizer...")
    lr = hyp.get('lr0', 0.01)
    momentum = hyp.get('momentum', 0.937)
    weight_decay = hyp.get('weight_decay', 0.0005)
    optimizer = nn.SGD(
        model.trainable_params(),
        learning_rate=lr,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    # 创建训练网络
    train_net = nn.TrainOneStepCell(loss_net, optimizer)
    train_net.set_train()
    
    # 创建数据加载器
    print("[INFO] Creating data loader...")
    if not train_path:
        raise ValueError("Training path not found in dataset YAML")
    
    data_gen, dataset_size = create_dataloader_ms(
        path=train_path,
        img_size=opt.imgsz,
        batch_size=opt.batch_size,
        augment=True,
        hyp=hyp,
        single_cls=False,
        stride=32,
        prefix="train: "
    )
    print(f"[INFO] Dataset size: {dataset_size} batches")
    
    # 创建保存目录
    save_dir = Path(opt.project) / opt.name
    if save_dir.exists() and not opt.exist_ok:
        # 如果目录存在且不允许覆盖，则创建新目录
        import time
        save_dir = Path(opt.project) / f"{opt.name}_{int(time.time())}"
    save_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    last_ckpt = weights_dir / "last.ckpt"
    best_ckpt = weights_dir / "best.ckpt"
    best_fitness = 0.0
    print(f"[INFO] Save directory: {save_dir}")
    
    # 每个 epoch 的记录，用于最后用所有 epoch 画 results.png（与 train.py 一致）
    data_dict["hyp"] = hyp
    results_rows = []
    lr0 = hyp.get("lr0", 0.01)

    # 训练循环
    print(f"\n[INFO] Starting training for {opt.epochs} epochs...")
    print(f"[INFO] Batch size: {opt.batch_size}, Dataset size: {dataset_size} batches")
    print("-"*60)

    for epoch in range(opt.epochs):
        print(f"\nEpoch {epoch+1}/{opt.epochs}")
        epoch_loss = 0.0
        epoch_loss_items = [0.0, 0.0, 0.0]  # box, obj, cls

        data_iter = data_gen()
        for batch_idx in range(dataset_size):
            try:
                imgs, targets = next(data_iter)
            except StopIteration:
                data_iter = data_gen()
                imgs, targets = next(data_iter)

            imgs_tensor = Tensor(imgs, dtype=mstype.float32)
            targets_tensor = Tensor(targets, dtype=mstype.float32)
            loss, loss_items = train_net(imgs_tensor, targets_tensor)

            loss_np = loss.asnumpy()
            loss_val = float(loss_np.item() if loss_np.size == 1 else loss_np[0])
            loss_items_np = [x.asnumpy() for x in loss_items]
            loss_items_val = [float(x.item() if x.size == 1 else x[0]) for x in loss_items_np]
            epoch_loss += loss_val
            for i in range(3):
                epoch_loss_items[i] += loss_items_val[i]

            if (batch_idx + 1) % 5 == 0 or batch_idx == 0:
                print(f"  Batch {batch_idx+1}/{dataset_size}: "
                      f"loss={loss_val:.4f}, "
                      f"box={loss_items_val[0]:.4f}, "
                      f"obj={loss_items_val[1]:.4f}, "
                      f"cls={loss_items_val[2]:.4f}")

        avg_loss = epoch_loss / dataset_size
        avg_loss_items = [x / dataset_size for x in epoch_loss_items]
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Box Loss: {avg_loss_items[0]:.4f}")
        print(f"  Obj Loss: {avg_loss_items[1]:.4f}")
        print(f"  Cls Loss: {avg_loss_items[2]:.4f}")

        # 每个 epoch 跑一次验证，只取指标不画图（与 train.py 一致，画图在训练结束后用 best 做一次）
        def _compute_val_loss(m, im, tgt):
            m.model[-1].training = True
            loss, items = loss_net(im, tgt)
            return loss, items

        if val_path:
            gc.collect()
            try:
                ms.ms_memory_recycle()  # 释放 MindSpore 缓存，避免验证时 CPU OOM
            except Exception:
                pass
            ret = run_validation(
                model,
                data_dict,
                save_dir,
                imgsz=opt.imgsz,
                batch_size=opt.val_batch_size,
                conf_thres=0.001,
                iou_thres=0.6,
                max_det=300,
                single_cls=False,
                plots=False,
                save_results_csv=False,
                compute_loss_fn=_compute_val_loss,
            )
            mp, mr, map50, map_val = ret[0], ret[1], ret[2], ret[3]
            val_box = ret[4] if len(ret) > 4 else 0.0
            val_obj = ret[5] if len(ret) > 5 else 0.0
            val_cls = ret[6] if len(ret) > 6 else 0.0
        else:
            mp, mr, map50, map_val = 0.0, 0.0, 0.0, 0.0
            val_box, val_obj, val_cls = 0.0, 0.0, 0.0

        results_rows.append((
            epoch + 1,
            avg_loss_items[0], avg_loss_items[1], avg_loss_items[2],
            mp, mr, map50, map_val,
            val_box, val_obj, val_cls,
            lr0, lr0, lr0,
        ))

        # 与 train.py 一致：只保存 last 和 best，不按 epoch 存多份
        fi = fitness([mp, mr, map50, map_val])
        final_epoch = (epoch + 1 == opt.epochs)
        if (not opt.nosave) or final_epoch:
            ms.save_checkpoint(model, str(last_ckpt))
            print(f"  Checkpoint saved: {last_ckpt}")
            if fi > best_fitness:
                best_fitness = fi
                ms.save_checkpoint(model, str(best_ckpt))
                print(f"  Best checkpoint saved: {best_ckpt} (fitness={fi:.4f})")

    # 用所有 epoch 的数据写 results.csv 并画 results.png（与 train.py 一致，最后用完整 CSV 画图）
    if results_rows:
        header = "epoch,train/box_loss,train/obj_loss,train/cls_loss,metrics/precision,metrics/recall,metrics/mAP_0.5,metrics/mAP_0.5:0.95,val/box_loss,val/obj_loss,val/cls_loss,x/lr0,x/lr1,x/lr2"
        with open(save_dir / "results.csv", "w") as f:
            f.write(header + "\n")
            for row in results_rows:
                f.write(("%d,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g\n") % row)
        _plot_results_csv(save_dir / "results.csv")
        print(f"[INFO] results.csv / results.png (all {len(results_rows)} epochs) saved to {save_dir}")

    # 与 train.py/val.py 一致：训练结束后用 best 模型做一次验证并画混淆矩阵、PR/F1 等曲线
    if val_path and best_ckpt.exists():
        print(f"\n[INFO] Validating best model {best_ckpt} with plots...")
        gc.collect()
        ms.load_checkpoint(str(best_ckpt), model)

        def _compute_val_loss_final(m, im, tgt):
            m.model[-1].training = True
            loss, items = loss_net(im, tgt)
            return loss, items

        run_validation(
            model,
            data_dict,
            save_dir,
            imgsz=opt.imgsz,
            batch_size=opt.val_batch_size,
            conf_thres=0.001,
            iou_thres=0.6,
            max_det=300,
            single_cls=False,
            plots=True,
            save_results_csv=False,
            compute_loss_fn=_compute_val_loss_final,
        )
        print(f"[INFO] Best model validation plots saved to {save_dir}")

    print("\n" + "="*60)
    print("[OK] Training completed!")
    print("="*60)


if __name__ == "__main__":
    opt = parse_args()
    try:
        train(opt)
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
