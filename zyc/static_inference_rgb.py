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


def handlerExit(signum, frame):
    global is_running
    log_info('I received: ', signum)
    # os._exit(0)
    is_running = False


def handlerSignal():
    signal.signal(signal.SIGALRM, handlerExit)
    signal.signal(signal.SIGTSTP, handlerExit)
    signal.signal(signal.SIGINT, handlerExit)

# YoloV7预测25200个box,静态模型，batchsize=1，输入rgb，opencv预处理，得到一个结果
def yolov7_images_single_batch():    
    model_path = ""
    image_path = ""
    device_id = ""
    output_path = ""
    if not os.path.exists(output_path): 
        os.makedirs(output_path)

    modelHeight, modelWidth = 640, 640
    if os.path.isdir(image_path):
        image_file_list = getAllImages(image_path)
        if len(image_file_list) < 1:
            log_error('no picture file found!')
            exit(1)
    else:
        image_file_list = [image_path]
    
    model = Model(device_id = device_id, model_path = model_path)
    model.init()

    for i, image_path in enumerate(image_file_list):
        if not is_running:  
            break
        
        original_image = cv2.imread(image_path)
        if original_image is None:
            log_error('load image {} failed!'.format(image_path))
            continue

        img = preprocess(original_image)
        model.load_input_data(img)
        model.execute()
        data, result = model.process_output()
        # 因为单batch只需要第一个元素，
        data = data[0]
        result = result[0][0]

        process=PostProcess(modelWidth, modelHeight, data, original_image)
        process.nms()
        process.drawBoxes()
        process.saveVisImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        log_info('process %05d/%05d......' % (i+1, len(image_file_list)))

    del model


if __name__ == '__main__':

    handlerSignal()
    


