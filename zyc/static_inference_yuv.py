# -*- coding:utf-8 -*-
import os
import sys
import acl
import cv2
import time
import argparse
import random
import numpy as np
import signal
from acllite_image import AclLiteImage
from acllite_imageproc import AclLiteImageProc

path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(path, "../acl_infer_lib"))
from utils import *
from logs import *
from constant import *
from Model import Model
from AclDVPP import AclDVPP
from postprocess import PostProcess

is_running = True


# YoloV7预测25200个box,静态模型，batchsize=1，输入yuv

def yolov7_images_single_batch():
    model_path = ""
    image_path = ""
    device_id = ""
    output_path = ""

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    modelHeight, modelWidth = 640, 640
    model = Model(device_id=device_id, model_path=model_path)
    dvpp = AclLiteImageProc()
    model.init()

    # time_ = time.time()
    image = AclLiteImage(image_path)
    image_dvpp = image.copy_to_dvpp()
    yuv_image = dvpp.jpegd(image_dvpp)
    resized_image = dvpp.resize(yuv_image, modelWidth, modelHeight)
    # log_info("resized_image.size=", resized_image.size)
    # log_info('model input size:', model.input_data[0]["size"])
    acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resized_image.data(),
                  resized_image.size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
    # log_info(f'image preprocess time cost:{time.time() - time_}')

    # time1 = time.time()
    model.execute()
    # log_info(f'device inference time cost:{time.time() - time1}')

    time2 = time.time()
    data, result = model.process_output()
    data = data[0]
    result = result[0][0]
    # log_info(f'data copy to host time cost:{time.time() - time2}')

    # time2 = time.time()
    process = PostProcess(modelWidth, modelHeight, data, image_path)
    process.nms()
    process.drawBoxes()
    process.saveVisImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
    # log_info(f'post process cost:{time.time() - time2}')

    dvpp.destroy()
    del model


def yolov7_images_single_batch_AclDVPP():
    # 使用自定义的AclDvpp，更加高效

    model_path = ""
    image_path = ""
    device_id = ""
    output_path = ""

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = Model(model_path, True, True, device_id)
    # dvpp = AclDVPP(model.stream)
    dvpp = AclDVPP()
    model.init()

    image_file_list = getAllImages(image_path)
    for i, image_path in enumerate(image_file_list):
        if not is_running:
            break
        ret = dvpp.load_image(image_path)
        if ret != SUCCESS:
            continue
        resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
        acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resize_out_dev,
                      resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
        model.execute()

        data, result = model.process_output_ex(1)
        data = data[0]
        result = result[0][0]

        process = PostProcess(modelWidth, modelHeight, data, image_path)
        process.nms()
        process.drawBoxes()
        process.saveVisImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        log_info('process %05d/%05d......' % (i + 1, len(image_file_list)))
    del dvpp
    del model
