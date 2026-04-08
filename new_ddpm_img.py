# -*- coding:UTF-8 -*-
from __future__ import division

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '4'

import warnings

from keras_preprocessing.image import list_pictures
from DDPM import *

warnings.filterwarnings("ignore")  # 忽略keras带来的满屏警告


def img_c_normal(img_c):
    mu = np.mean(img_c, axis=0)
    sigma = np.std(img_c, axis=0)
    new_img_c = (img_c - mu) / sigma
    return new_img_c


def cyk_normal(img):
    img_c0 = img_c_normal(img[:, :, 0])
    img_c1 = img_c_normal(img[:, :, 1])
    img_c2 = img_c_normal(img[:, :, 2])
    normal_img = np.dstack((img_c0, img_c1, img_c2))
    return normal_img


model = ddpm_model()

rgb_imgs = list_pictures("./imgs/rgb", "jpg")

for rgb_path in rgb_imgs:
    img_name = rgb_path.split('/')[-1]
    ddpm_rgb = imread(rgb_path)
    ddpm_lwir = imread("./imgs/thermal/" + img_name)
    # normal_img = cyk_normal(np.sqrt(np.sqrt(ddpm_lwir + ddpm_rgb))) / 2
    normal_img = (ddpm_lwir + ddpm_rgb) / 2
    imwrite("./imgs/fusion/" + img_name, cv2.resize(normal_img.astype('uint8'), (640, 512)))
    # normal_img = np.random.randn(128, 128, 3)  # 16,256,256,3
    ddpm_img = np.array(normal_img)[None, :]
    # cv2.imwrite("fusion.png", cv2.resize(normal_img.astype('uint8'), (640, 512)))
    # f_re = origin_sample(model, ddpm_img)
    f_re = sample_inter(ddpm_img, model, t0=500)
    f_re = cv2.resize(f_re, (640, 512))
    imwrite("./imgs/ddpm/" + img_name, f_re)

# img_data_Day_path = list_pictures('./data/kustdronefail/Day/images/FIR', 'jpg')
# img_data_Night_path = list_pictures('./data/kustdronefail/Night/images/FIR', 'jpg')
# img_data_Day_img = np.random.choice(img_data_Day_path, 696)
# img_data_Night_img = np.random.choice(img_data_Night_path, 272)
# img_fir_data = [img_data_Day_img, img_data_Night_img]
#
# for img_sence in img_fir_data:
#     for i in img_sence:
#         dot, _, _, sence, _, _, img_name = i.split('/')
#         rgb_imgs = dot[
#                        0] + '/' + 'data/kustdronefail' + '/' + sence + '/' + 'images' + '/' + 'VISIBLE' + '/' + 'visible' + img_name[
#                                                                                                                             3:]
#         ddpm_lwir = imread(i)
#         ddpm_rgb = imread(rgb_imgs)
#         normal_img = cyk_normal(np.sqrt(np.sqrt(ddpm_lwir + ddpm_rgb))) / 2
#         ddpm_img = np.array(normal_img)[None, :]
#         f_re = sample(ddpm_img, model)
#         f_re = cv2.resize(f_re, (640, 512))
#         cv2.imwrite(dot[0] + '/' + 'data/ddpm' + '/' + 'images/' + sence + '/' + 'visible' + img_name[3:], f_re)
