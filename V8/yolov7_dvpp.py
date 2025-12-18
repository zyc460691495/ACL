import os
import sys
import acl
import cv2
import time
import struct
import argparse
import numpy as np
import cv2 as cv
from PIL import Image
from utils import *
#from ACL_inference import ACL_inference
from ACL_inference1 import ACL_inference1
from postprocess import PostProcess
from acl_dvpp import Dvpp


def transfer_to_device(img_path, d_type=np.uint8):
    img = np.fromfile(img_path, dtype=d_type)
    if "bytes_to_ptr" in dir(acl.util):
        bytes_data = img.tobytes()
        img_ptr = acl.util.bytes_to_ptr(bytes_data)
    else:
        img_ptr = acl.util.numpy_to_ptr(img)

    img_buffer_size = img.itemsize * img.size
    img_device, ret = acl.media.dvpp_malloc(img_buffer_size)
    check_ret("acl.media.dvpp_malloc", ret)
    ret = acl.rt.memcpy(img_device,
                        img_buffer_size,
                        img_ptr,
                        img_buffer_size,
                        ACL_MEMCPY_HOST_TO_DEVICE)
    check_ret("acl.rt.memcpy", ret)

    return img_device, img_buffer_size

device_id  = 3
def yolov7_dvpp_inference_demo1():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om')
    #parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    #parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/image/classification/surfboard')
    parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    #parser.add_argument('--output_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/image/yolov7_detect_result/surfboard1')
    parser.add_argument('--output_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/image/pyacl_dvpp')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    modelHeight, modelWidth = 640, 640
    model = ACL_inference1(device_id)
    dvpp_process = Dvpp(model.stream, modelWidth, modelHeight)
    model.load_model(model_path)
    model.get_model_desc()
    model.gen_input_dataset()
    model.gen_output_dataset()

    for image_path in getAllImages(args.image_dir):
        ##########################################################
        time_ = time.time()
        #with Image.open(image_path) as image_file:
         #   width, height = image_file.size
        image = cv2.imread(image_path)
        width, height = image.shape[1], image.shape[0]
        img_device, img_buffer_size = transfer_to_device(image_path, np.uint8)

        # decode and resize
        dvpp_output_buffer, dvpp_output_size = dvpp_process.run(img_device, img_buffer_size, width, height)
        print('img_buffer_size:{}, model input size:{}, dvpp_output_size:{}'.format(img_buffer_size, model.input_data[0]["size"], dvpp_output_size))

        acl.rt.memcpy(model.input_data[0]["buffer"], 
                      model.input_data[0]["size"], 
                      dvpp_output_buffer,
                      dvpp_output_size, 
                      ACL_MEMCPY_DEVICE_TO_DEVICE) #ACL_MEMCPY_DEVICE_TO_DEVICE
        
        model.execute()
        data, result = model.process_output()
        data = data[0]
        result = result[0][0]

        if img_device:
            acl.media.dvpp_free(img_device)
        #######################################结果后处理#############################################
        time_ = time.time()
        #process=PostProcess(modelWidth, modelHeight, data, image_path)
        process=PostProcess(modelWidth, modelHeight, data, image)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        print(f'post process cost:{(time.time() - time_)*1000} ms')

    del dvpp_process
    model.unload_model()
    model.destroy_input_data()
    model.destroy_output_data()
    model.destory()

def main():
    yolov7_dvpp_inference_demo1()
    

if __name__ == "__main__":
    main()