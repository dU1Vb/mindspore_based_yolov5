# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""MindSpore dataloaders for YOLOv5."""

import glob
import os
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS

# Image formats
IMG_FORMATS = "bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp", "pfm"


def img2label_paths(img_paths):
    """Generate label paths from image paths."""
    sa, sb = os.sep + "images" + os.sep, os.sep + "labels" + os.sep
    return [sb.join(x.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt" for x in img_paths]


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleup=True, stride=32):
    """Resize and pad image while meeting stride-multiple constraints."""
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleup:
        dw, dh = 0.0, 0.0

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, (r, r), (dw, dh)


def xywhn2xyxy(x, w=640, h=640, padw=0, padh=0):
    """Convert normalized xywh to pixel xyxy format."""
    y = np.copy(x)
    y[:, 0] = w * (x[:, 0] - x[:, 2] / 2) + padw  # top left x
    y[:, 1] = h * (x[:, 1] - x[:, 3] / 2) + padh  # top left y
    y[:, 2] = w * (x[:, 0] + x[:, 2] / 2) + padw  # bottom right x
    y[:, 3] = h * (x[:, 1] + x[:, 3] / 2) + padh  # bottom right y
    return y


def xyxy2xywhn(x, w=640, h=640, clip=False, eps=0.0):
    """Convert pixel xyxy format to normalized xywh."""
    if clip:
        x[:, [0, 2]] = x[:, [0, 2]].clip(0, w - eps)  # x1, x2
        x[:, [1, 3]] = x[:, [1, 3]].clip(0, h - eps)  # y1, y2
    y = np.copy(x)
    y[:, 0] = ((x[:, 0] + x[:, 2]) / 2) / w  # x center
    y[:, 1] = ((x[:, 1] + x[:, 3]) / 2) / h  # y center
    y[:, 2] = (x[:, 2] - x[:, 0]) / w  # width
    y[:, 3] = (x[:, 3] - x[:, 1]) / h  # height
    return y


class LoadImagesAndLabels:
    """Load images and labels for YOLOv5 training."""

    def __init__(
        self,
        path,
        img_size=640,
        batch_size=16,
        augment=False,
        hyp=None,
        rect=False,
        image_weights=False,
        cache_images=False,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix="",
    ):
        """Initialize dataset."""
        self.img_size = img_size
        self.augment = augment
        self.hyp = hyp or {}
        self.rect = rect
        self.image_weights = image_weights
        self.stride = stride
        self.path = path
        self.single_cls = single_cls

        # Get image files
        try:
            f = []
            for p in path if isinstance(path, list) else [path]:
                p = Path(p)
                if p.is_dir():
                    f += glob.glob(str(p / "**" / "*.*"), recursive=True)
                elif p.is_file():
                    with open(p) as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace("./", parent, 1) if x.startswith("./") else x for x in t]
                else:
                    raise FileNotFoundError(f"{prefix}{p} does not exist")
            self.im_files = sorted(x.replace("/", os.sep) for x in f if x.split(".")[-1].lower() in IMG_FORMATS)
            assert self.im_files, f"{prefix}No images found"
        except Exception as e:
            raise Exception(f"{prefix}Error loading data from {path}: {e}") from e

        # Get label files
        self.label_files = img2label_paths(self.im_files)

        # Load labels
        self.labels = []
        for label_file in self.label_files:
            labels = []
            if os.path.exists(label_file):
                with open(label_file, "r") as f:
                    for line in f:
                        line = line.strip().split()
                        if line:
                            cls = int(line[0])
                            if self.single_cls:
                                cls = 0
                            x, y, w, h = map(float, line[1:5])
                            labels.append([cls, x, y, w, h])
            self.labels.append(np.array(labels, dtype=np.float32) if labels else np.zeros((0, 5), dtype=np.float32))

        self.n = len(self.im_files)
        self.indices = range(self.n)

    def __len__(self):
        """Return dataset length."""
        return self.n

    def __getitem__(self, index):
        """Get one item from dataset."""
        index = self.indices[index] if isinstance(index, int) else index

        # Load image
        im_file = self.im_files[index]
        im = cv2.imread(im_file)
        if im is None:
            raise ValueError(f"Image not found: {im_file}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h0, w0 = im.shape[:2]

        # Letterbox - ensure exact size
        shape = self.img_size
        im, ratio, pad = letterbox(im, shape, auto=False, scaleup=self.augment, stride=self.stride)
        h, w = im.shape[:2]
        
        # Ensure exact size match
        if h != shape or w != shape:
            im = cv2.resize(im, (shape, shape), interpolation=cv2.INTER_LINEAR)
            h, w = shape, shape

        # Load labels
        labels = self.labels[index].copy()
        if labels.size:
            # Convert normalized xywh to pixel xyxy
            labels[:, 1:] = xywhn2xyxy(labels[:, 1:], w, h, pad[0], pad[1])
            # Convert back to normalized xywh for training
            labels[:, 1:] = xyxy2xywhn(labels[:, 1:], w, h)

        # Simple augmentation
        if self.augment:
            # Random flip
            if random.random() < self.hyp.get("fliplr", 0.5):
                im = cv2.flip(im, 1)
                if labels.size:
                    labels[:, 1] = 1.0 - labels[:, 1]  # flip x

            # HSV augmentation
            if self.hyp.get("hsv_h", 0) or self.hyp.get("hsv_s", 0) or self.hyp.get("hsv_v", 0):
                im = augment_hsv(im, self.hyp.get("hsv_h", 0), self.hyp.get("hsv_s", 0), self.hyp.get("hsv_v", 0))

        # Convert to CHW format and normalize
        im = im.transpose(2, 0, 1)  # HWC to CHW
        im = im.astype(np.float32) / 255.0  # Normalize to [0, 1]

        # Return format: image, labels, path, shape
        # Labels format: (n, 6) where each row is [batch_idx, class, x, y, w, h]
        # We'll set batch_idx to 0 here, it will be set correctly in collate_fn
        if labels.size:
            labels_with_batch = np.zeros((len(labels), 6), dtype=np.float32)
            labels_with_batch[:, 0] = 0  # batch_idx (will be set in collate_fn)
            labels_with_batch[:, 1:] = labels
            return im, labels_with_batch, im_file, (h0, w0)
        else:
            return im, np.zeros((0, 6), dtype=np.float32), im_file, (h0, w0)


def augment_hsv(im, hgain=0.5, sgain=0.5, vgain=0.5):
    """HSV color-space augmentation."""
    if hgain or sgain or vgain:
        r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1  # random gains
        hue, sat, val = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
        dtype = im.dtype  # uint8

        x = np.arange(0, 256, dtype=np.int16)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        cv2.cvtColor(im_hsv, cv2.COLOR_HSV2RGB, dst=im)  # no return needed
    return im


def collate_fn(batch):
    """Collate function for batching."""
    imgs, labels, paths, shapes = zip(*batch)
    
    # Ensure all images have the same shape
    img_shapes = [img.shape for img in imgs]
    if len(set(img_shapes)) > 1:
        # Find max dimensions
        max_c, max_h, max_w = max(s[0] for s in img_shapes), max(s[1] for s in img_shapes), max(s[2] for s in img_shapes)
        # Pad images to same size
        padded_imgs = []
        for img in imgs:
            c, h, w = img.shape
            if (h, w) != (max_h, max_w):
                # Pad image
                pad_h = max_h - h
                pad_w = max_w - w
                padded = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0.5)
                padded_imgs.append(padded)
            else:
                padded_imgs.append(img)
        imgs = padded_imgs
    
    # Stack images
    imgs = np.stack(imgs, axis=0)
    
    # Merge labels and set correct batch indices
    all_labels = []
    for batch_idx, label in enumerate(labels):
        if label.size > 0:
            label[:, 0] = batch_idx
            all_labels.append(label)
    
    if all_labels:
        labels_merged = np.concatenate(all_labels, axis=0)
    else:
        labels_merged = np.zeros((0, 6), dtype=np.float32)
    
    return imgs, labels_merged, list(paths), list(shapes)


def create_dataloader_ms(path, img_size=640, batch_size=16, augment=False, hyp=None, 
                         single_cls=False, stride=32, prefix=""):
    """Create MindSpore dataloader."""
    dataset = LoadImagesAndLabels(
        path=path,
        img_size=img_size,
        batch_size=batch_size,
        augment=augment,
        hyp=hyp,
        single_cls=single_cls,
        stride=stride,
        prefix=prefix,
    )
    
    def generator():
        """Generator function for dataset."""
        indices = list(range(len(dataset)))
        if augment:
            random.shuffle(indices)
        
        batch = []
        for idx in indices:
            batch.append(dataset[idx])
            if len(batch) == batch_size:
                imgs, labels, paths, shapes = collate_fn(batch)
                yield imgs, labels
                batch = []
        
        # Handle remaining samples
        if batch:
            imgs, labels, paths, shapes = collate_fn(batch)
            yield imgs, labels
    
    return generator, len(dataset) // batch_size + (1 if len(dataset) % batch_size else 0)
