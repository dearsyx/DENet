# -*- coding:UTF-8 -*-
from __future__ import division
import cv2
import numpy as np
import os
from keras_preprocessing.image import list_pictures
from DDPM import *
from keras import backend as K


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

img_data_Day_path = list_pictures('./data/kustdronefail/Day/images/FIR', 'jpg')
img_data_Night_path = list_pictures('./data/kustdronefail/Night/images/FIR', 'jpg')
img_data_Day_img = np.random.choice(img_data_Day_path, 696)
img_data_Night_img = np.random.choice(img_data_Night_path, 272)
img_fir_data = [img_data_Day_img, img_data_Night_img]

for img_sence in img_fir_data:
    for i in img_sence:
        dot, _, _, sence, _, _, img_name = i.split('/')
        rgb_imgs = dot[
                       0] + '/' + 'data/kustdronefail' + '/' + sence + '/' + 'images' + '/' + 'VISIBLE' + '/' + 'visible' + img_name[
                                                                                                                            3:]
        ddpm_lwir = imread(i)
        ddpm_rgb = imread(rgb_imgs)
        normal_img = cyk_normal(np.sqrt(np.sqrt(ddpm_lwir + ddpm_rgb))) / 2
        ddpm_img = np.array(normal_img)[None, :]
        f_re = sample(ddpm_img, model)
        f_re = cv2.resize(f_re, (640, 512))
        cv2.imwrite(dot[0] + '/' + 'data/ddpm' + '/' + 'images/' + sence + '/' + 'visible' + img_name[3:], f_re)
