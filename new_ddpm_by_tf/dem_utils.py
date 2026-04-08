import os
import glob
import cv2
import numpy as np


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def is_image_file(path):
    return path.lower().endswith(IMAGE_EXTS)


def list_image_files(folder):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(folder, "*" + ext)))
        files.extend(glob.glob(os.path.join(folder, "*" + ext.upper())))
    files = sorted(list(set(files)))
    return files


def list_paired_images(rgb_dir, lwir_dir):
    rgb_files = list_image_files(rgb_dir)
    lwir_files = list_image_files(lwir_dir)

    rgb_map = {}
    lwir_map = {}
    for p in rgb_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        rgb_map[stem] = p
    for p in lwir_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        lwir_map[stem] = p

    common = sorted(set(rgb_map.keys()) & set(lwir_map.keys()))
    pairs = [(rgb_map[s], lwir_map[s]) for s in common]
    return pairs


def load_color_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("Failed to read image: %s" % path)
    return img


def to_float01(img_bgr):
    return img_bgr.astype(np.float32) / 255.0


def to_uint8(img_float):
    return np.clip(img_float * 255.0, 0.0, 255.0).astype(np.uint8)


def fuse_average(rgb_float, lwir_float):
    return 0.5 * (rgb_float + lwir_float)


def resize_image(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
