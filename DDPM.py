from keras.models import load_model
import cv2
import numpy as np
import tensorflow as tf
from keras import backend as K
from bert4keras.layers import ScaleOffset
from bert4keras.optimizers import Adam
from bert4keras.optimizers import extend_with_layer_adaptation
from bert4keras.optimizers import extend_with_piecewise_linear_lr
from bert4keras.optimizers import extend_with_exponential_moving_average
from tqdm import tqdm

import numpy as np

img_size = 128  # 如果只想快速实验，可以改为64     ##### 128
embedding_size = 128
# 超参数选择
T = 1000  ###1000
alpha = np.sqrt(1 - 0.02 * np.arange(1, T + 1) / T)
beta = np.sqrt(1 - alpha ** 2)
bar_alpha = np.cumprod(alpha)
bar_beta = np.sqrt(1 - bar_alpha ** 2)
sigma = beta.copy()
t0 = 0


class GroupNorm(ScaleOffset):
    """定义GroupNorm，默认groups=32
    """

    def call(self, inputs):
        inputs = K.reshape(inputs, (-1, 32), -1)
        mean, variance = tf.nn.moments(inputs, axes=[1, 2, 3], keepdims=True)
        inputs = (inputs - mean) * tf.rsqrt(variance + 1e-6)
        inputs = K.flatten(inputs, -2)
        return super(GroupNorm, self).call(inputs)


OPT = extend_with_layer_adaptation(Adam)
OPT = extend_with_piecewise_linear_lr(OPT)  # 此时就是LAMB优化器
OPT = extend_with_exponential_moving_average(OPT)  # 加上滑动平均
optimizer = OPT(
    learning_rate=1e-3,
    ema_momentum=0.9999,
    exclude_from_layer_adaptation=['Norm', 'bias'],
    lr_schedule={
        4000: 1,  # Warmup步数
        20000: 0.5,
        40000: 0.1,
    }
)


def l2_loss(y_true, y_pred):
    """用l2距离为损失，不能用mse代替
    """
    return K.sum((y_true - y_pred) ** 2, axis=[1, 2, 3])


def ddpm_model():
    print('Initialization DDPM model------')
    # chuanjian graph
    model = load_model('./data/models/model.weights',
                       custom_objects={'GroupNorm': GroupNorm, 'optimizer': optimizer, 'l2_loss': l2_loss})
    return model


# def imwrite(path, figure):
#     """归一化到了[-1, 1]的图片矩阵保存为图片
#     """
#     figure = (figure + 1) / 2 * 255
#     figure = np.round(figure, 0).astype('uint8')
#     cv2.imwrite(path, figure)

def imread(path, crop_size=None):
    """读取图片
    """
    img = cv2.imread(path)
    height, width = img.shape[:2]
    if crop_size is None:
        crop_size = min([height, width])
    else:
        crop_size = min([crop_size, height, width])
    height_x = (height - crop_size + 1) // 2
    width_x = (width - crop_size + 1) // 2
    x = img[height_x:height_x + crop_size, width_x:width_x + crop_size]
    if x.shape[:2] != (img_size, img_size):
        x = cv2.resize(x, (img_size, img_size))
    # x = x.astype('float32')
    # x = x / 255 * 2 - 1
    return x


def sample(z_samples, model):
    '''pars；z_samples,model
    pars；z_samples, shape--[?,128,128,3]
    model:DDPM'''
    # 加燥
    # 采样
    for t in tqdm(range(t0, T), ncols=0):
        t = T - t - 1
        bt = np.array([[t]] * z_samples.shape[0])  # 16,1
        z_samples -= beta[t] ** 2 / bar_beta[t] * model.predict([z_samples, bt])
        z_samples /= alpha[t]
        z_samples += np.random.randn(*z_samples.shape) * sigma[t]
    x_samples = np.clip(z_samples, -1, 1)
    figure = (x_samples[0] + 1) / 2 * 255
    figure = np.round(figure, 0).astype('uint8')
    return figure
