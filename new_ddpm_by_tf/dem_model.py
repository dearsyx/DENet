import numpy as np
import tensorflow as tf

tf.compat.v1.disable_eager_execution()


class SimpleDiffusionDEM(object):
    def __init__(self, image_size=256, channels=3, timesteps=100, lr=1e-4):
        self.image_size = image_size
        self.channels = channels
        self.timesteps = timesteps
        self.lr = lr

        self.betas = np.linspace(1e-4, 2e-2, timesteps, dtype=np.float32)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas).astype(np.float32)

        self._build_graph()

    def _noise_predictor(self, x, t_embed, reuse=False):
        with tf.compat.v1.variable_scope("dem_noise_predictor", reuse=reuse):
            h = tf.concat([x, t_embed], axis=-1)
            h = tf.compat.v1.layers.conv2d(h, 64, 3, padding="same", activation=tf.nn.relu, name="conv1")
            h = tf.compat.v1.layers.conv2d(h, 64, 3, padding="same", activation=tf.nn.relu, name="conv2")
            h = tf.compat.v1.layers.conv2d(h, 64, 3, padding="same", activation=tf.nn.relu, name="conv3")
            out = tf.compat.v1.layers.conv2d(h, self.channels, 3, padding="same", activation=None, name="conv_out")
            return out

    def _build_t_map(self, t_tensor, batch_size):
        h = self.image_size
        w = self.image_size
        t_float = tf.cast(t_tensor, tf.float32) / float(self.timesteps)
        t_map = tf.reshape(t_float, [batch_size, 1, 1, 1])
        t_map = tf.tile(t_map, [1, h, w, 1])
        return t_map

    def _build_graph(self):
        h = self.image_size
        w = self.image_size

        self.x0 = tf.compat.v1.placeholder(tf.float32, [None, h, w, self.channels], name="x0")
        self.noise = tf.compat.v1.placeholder(tf.float32, [None, h, w, self.channels], name="noise")
        self.t = tf.compat.v1.placeholder(tf.int32, [None], name="t")

        alpha_bars_tf = tf.constant(self.alpha_bars, dtype=tf.float32)
        ab_t = tf.gather(alpha_bars_tf, self.t)
        ab_t = tf.reshape(ab_t, [-1, 1, 1, 1])

        sqrt_ab_t = tf.sqrt(ab_t)
        sqrt_one_minus_ab_t = tf.sqrt(1.0 - ab_t)
        self.xt = sqrt_ab_t * self.x0 + sqrt_one_minus_ab_t * self.noise

        t_map_train = self._build_t_map(self.t, -1)
        self.noise_pred = self._noise_predictor(self.xt, t_map_train, reuse=False)
        self.loss = tf.reduce_mean(tf.square(self.noise - self.noise_pred))
        self.train_op = tf.compat.v1.train.AdamOptimizer(self.lr).minimize(self.loss)

        self.xt_infer = tf.compat.v1.placeholder(tf.float32, [None, h, w, self.channels], name="xt_infer")
        self.t_infer = tf.compat.v1.placeholder(tf.int32, [None], name="t_infer")
        t_map_infer = self._build_t_map(self.t_infer, -1)
        self.noise_pred_infer = self._noise_predictor(self.xt_infer, t_map_infer, reuse=True)

        self.saver = tf.compat.v1.train.Saver(max_to_keep=5)

    def train_step(self, sess, x0_batch):
        batch_size = x0_batch.shape[0]
        t_batch = np.random.randint(0, self.timesteps, size=(batch_size,), dtype=np.int32)
        noise_batch = np.random.randn(*x0_batch.shape).astype(np.float32)

        feed = {
            self.x0: x0_batch,
            self.noise: noise_batch,
            self.t: t_batch,
        }
        loss, _ = sess.run([self.loss, self.train_op], feed_dict=feed)
        return float(loss)

    def sample_from_fused(self, sess, fused_batch):
        x_t = np.array(fused_batch, dtype=np.float32)

        t_last = self.timesteps - 1
        ab_last = self.alpha_bars[t_last]
        noise = np.random.randn(*x_t.shape).astype(np.float32)
        x_t = np.sqrt(ab_last) * x_t + np.sqrt(1.0 - ab_last) * noise

        for t in range(self.timesteps - 1, -1, -1):
            t_batch = np.full((x_t.shape[0],), t, dtype=np.int32)
            eps_pred = sess.run(
                self.noise_pred_infer,
                feed_dict={
                    self.xt_infer: x_t,
                    self.t_infer: t_batch,
                },
            )

            ab_t = self.alpha_bars[t]
            ab_prev = self.alpha_bars[t - 1] if t > 0 else 1.0

            x0_pred = (x_t - np.sqrt(1.0 - ab_t) * eps_pred) / np.sqrt(ab_t + 1e-8)
            x_t = np.sqrt(ab_prev) * x0_pred + np.sqrt(1.0 - ab_prev) * eps_pred

        return np.clip(x_t, 0.0, 1.0)
