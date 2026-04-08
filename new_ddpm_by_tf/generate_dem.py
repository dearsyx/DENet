import os
import argparse
import numpy as np
import cv2
import tensorflow as tf

from dem_utils import list_paired_images, load_color_image, to_float01, to_uint8, fuse_average, resize_image, ensure_dir
from dem_model import SimpleDiffusionDEM


def restore_checkpoint(sess, saver, ckpt_path):
    if os.path.isdir(ckpt_path):
        latest = tf.train.latest_checkpoint(ckpt_path)
        if latest is None:
            raise RuntimeError("No checkpoint found in directory: %s" % ckpt_path)
        saver.restore(sess, latest)
        return latest
    saver.restore(sess, ckpt_path)
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="Generate DEM-enhanced RGB/LWIR image pairs")
    parser.add_argument("--rgb_dir", type=str, required=True)
    parser.add_argument("--lwir_dir", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_rgb_dir", type=str, required=True)
    parser.add_argument("--out_lwir_dir", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--inject_weight", type=float, default=0.5)
    args = parser.parse_args()

    ensure_dir(args.out_rgb_dir)
    ensure_dir(args.out_lwir_dir)

    pairs = list_paired_images(args.rgb_dir, args.lwir_dir)
    if len(pairs) == 0:
        raise RuntimeError("No paired images found. Check file names in both folders.")

    model = SimpleDiffusionDEM(
        image_size=args.image_size,
        channels=3,
        timesteps=args.timesteps,
        lr=args.lr,
    )

    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True

    with tf.compat.v1.Session(config=config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        loaded = restore_checkpoint(sess, model.saver, args.ckpt)
        print("Loaded checkpoint:", loaded)

        for idx, (rgb_path, lwir_path) in enumerate(pairs, 1):
            rgb_raw = load_color_image(rgb_path)
            lwir_raw = load_color_image(lwir_path)

            h, w = rgb_raw.shape[:2]
            rgb = to_float01(rgb_raw)
            lwir = to_float01(lwir_raw)

            rgb_small = resize_image(rgb, args.image_size)
            lwir_small = resize_image(lwir, args.image_size)
            fused_small = fuse_average(rgb_small, lwir_small)

            dem_small = model.sample_from_fused(sess, fused_small[None, ...])[0]
            delta_small = dem_small - fused_small
            delta = cv2.resize(delta_small, (w, h), interpolation=cv2.INTER_LINEAR)

            enhanced_rgb = np.clip(rgb + args.inject_weight * delta, 0.0, 1.0)
            enhanced_lwir = np.clip(lwir + args.inject_weight * delta, 0.0, 1.0)

            rgb_name = os.path.basename(rgb_path)
            lwir_name = os.path.basename(lwir_path)
            cv2.imwrite(os.path.join(args.out_rgb_dir, rgb_name), to_uint8(enhanced_rgb))
            cv2.imwrite(os.path.join(args.out_lwir_dir, lwir_name), to_uint8(enhanced_lwir))

            if idx % 20 == 0 or idx == len(pairs):
                print("Processed %d/%d" % (idx, len(pairs)))


if __name__ == "__main__":
    main()
