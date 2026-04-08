import os
import argparse
import numpy as np
import tensorflow as tf

from dem_utils import list_paired_images, load_color_image, to_float01, fuse_average, resize_image, ensure_dir
from dem_model import SimpleDiffusionDEM


def make_batch(pairs, batch_size, image_size):
    ids = np.random.randint(0, len(pairs), size=(batch_size,))
    batch = []
    for idx in ids:
        rgb_path, lwir_path = pairs[idx]
        rgb = to_float01(load_color_image(rgb_path))
        lwir = to_float01(load_color_image(lwir_path))
        rgb = resize_image(rgb, image_size)
        lwir = resize_image(lwir, image_size)
        fused = fuse_average(rgb, lwir)
        batch.append(fused)
    return np.stack(batch, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Train a simple DEM diffusion model")
    parser.add_argument("--rgb_dir", type=str, required=True)
    parser.add_argument("--lwir_dir", type=str, required=True)
    parser.add_argument("--ckpt_dir", type=str, default="DEM/checkpoints")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=1)
    args = parser.parse_args()

    ensure_dir(args.ckpt_dir)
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

        for epoch in range(1, args.epochs + 1):
            losses = []
            for step in range(1, args.steps_per_epoch + 1):
                x0_batch = make_batch(pairs, args.batch_size, args.image_size)
                loss = model.train_step(sess, x0_batch)
                losses.append(loss)

                if step % 20 == 0:
                    print("Epoch %d/%d Step %d/%d Loss %.6f" % (
                        epoch, args.epochs, step, args.steps_per_epoch, float(np.mean(losses))))

            print("Epoch %d done. Avg loss: %.6f" % (epoch, float(np.mean(losses))))

            if epoch % args.save_every == 0:
                save_path = os.path.join(args.ckpt_dir, "dem_epoch_%03d.ckpt" % epoch)
                model.saver.save(sess, save_path)
                print("Saved checkpoint:", save_path)


if __name__ == "__main__":
    main()
