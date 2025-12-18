# -*- coding:utf-8 -*-
import os
import sys
import acl
import cv2
import time
import argparse
import random
import numpy as np
import cv2 as cv
import signal
from acllite_image import AclLiteImage
from acllite_imageproc import AclLiteImageProc
from postprocess import PostProcess
from utils import *
from ACL_inference1 import ACL_inference1
from AclDVPP import AclDVPP

is_running = True


# YoloV7预测25200个box
def yolov7_rgb_inference_demo():
    parser = argparse.ArgumentParser(description="Demo of yolov7 rgb inference")
    # 添加需要的参数
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000_rgb.om')
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_rgb_1.om')
    # parser.add_argument('--image', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    # parser.add_argument('--output_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport/pyrgb')
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyacl.rgb.bus')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    image_path = args.image
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    modelHeight, modelWidth = 640, 640
    if os.path.isdir(image_path):
        image_file_list = getAllImages(image_path)
        if len(image_file_list) < 1:
            log_error('no picture file found!')
            exit(1)
    else:  # file
        image_file_list = [image_path]

    model = ACL_inference1(device_id, model_path)
    model.init()

    for i, image_path in enumerate(image_file_list):
        if not is_running:
            break
        # time_ = time.time()
        img_ = cv2.imread(image_path)
        if img_ is None:
            log_error('load image {} failed!'.format(image_path))
            continue
        img = preprocess(img_)
        # log_info(f'image preprocess time cost:{time.time() - time_}')

        model.load_input_data(img)
        model.execute()
        data, result = model.process_output()
        data = data[0]
        result = result[0][0]

        # time2 = time.time()
        process = PostProcess(modelWidth, modelHeight, data, image_path)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        # log_info(f'post process cost:{time.time() - time2}')
        log_info('process %05d/%05d......' % (i + 1, len(image_file_list)))
        if i > 10:
            break

    del model


def yolov7_dvpp_inference_demo():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_rgb_1.om')
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om')
    parser.add_argument('--image', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus/000001.jpg')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/aclliteDvpp.bus')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    image_path = args.image
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    modelHeight, modelWidth = 640, 640
    model = ACL_inference1(device_id, model_path)
    dvpp = AclLiteImageProc()
    model.init()

    ##########################################################
    time_ = time.time()
    image = AclLiteImage(image_path)
    image_dvpp = image.copy_to_dvpp()
    yuv_image = dvpp.jpegd(image_dvpp)
    resized_image = dvpp.resize(yuv_image, modelWidth, modelHeight)
    log_info("resized_image.size=", resized_image.size)
    log_info('model input size:', model.input_data[0]["size"])
    # copy data to device
    acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resized_image.data(),
                  resized_image.size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
    log_info(f'image preprocess time cost:{time.time() - time_}')
    ############################################################################

    #############################################################
    time1 = time.time()
    model.execute()
    log_info(f'device inference time cost:{time.time() - time1}')
    ########################################################

    time2 = time.time()
    data, result = model.process_output()
    data = data[0]
    result = result[0][0]
    log_info(f'data copy to host time cost:{time.time() - time2}')

    #######################################结果后处理#############################################
    time2 = time.time()
    process = PostProcess(modelWidth, modelHeight, data, image_path)
    process.getAllBox()
    process.getFinalBox()
    process.drawAllBox()
    process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
    log_info(f'post process cost:{time.time() - time2}')

    dvpp.destroy()
    del model


def yolov7_dvpp_inference_demo1():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus3')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelHeight, modelWidth = 640, 640
    model = ACL_inference1(device_id, model_path)
    dvpp = AclLiteImageProc()
    model.init()

    for i, image_path in enumerate(getAllImages(args.image_dir)):
        ##########################################################
        if not is_running:
            break
        time_ = time.time()
        image = AclLiteImage(image_path)
        image_dvpp = image.copy_to_dvpp()
        yuv_image = dvpp.jpegd(image_dvpp)
        resized_image = dvpp.resize(yuv_image, modelWidth, modelHeight)
        acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resized_image.data(),
                      resized_image.size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
        ############################################################################

        #############################################################
        # time_ = time.time()
        model.execute()
        # log_info(f'device inference time cost:{(time.time() - time_)*1000} ms')
        ########################################################

        data, result = model.process_output()
        data = data[0]
        result = result[0][0]

        #######################################结果后处理#############################################
        time_ = time.time()
        process = PostProcess(modelWidth, modelHeight, data, image_path)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        log_info(f'post process cost:{(time.time() - time_) * 1000} ms')
        if i > 10: break

    dvpp.destroy()
    del model


def yolov7_dvpp_inference_demo2():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/googlenet_dynamicbatch/googlenet_dynamicbatch_1_2_4_8_16_32_64_80_96_128.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus8886')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(model_path, True, device_id)
    dvpp = AclDVPP(model.stream)
    model.init()
    input()

    image_file_list = getAllImages(args.image_dir)
    for i, image_path in enumerate(image_file_list):
        if not is_running:
            break
        ret = dvpp.load_image(image_path)
        if ret != SUCCESS:
            # log_error('')
            continue
        resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
        acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resize_out_dev,
                      resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE

        #############################################################
        # time_ = time.time()
        model.execute()
        # print(f'device inference time cost:{(time.time() - time_)*1000} ms')
        ########################################################

        # data, result = model.process_output()
        data, result = model.process_output_ex(1)
        data = data[0]
        result = result[0][0]

        #######################################结果后处理#############################################
        # time_ = time.time()
        process = PostProcess(modelWidth, modelHeight, data, image_path)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
        log_info('process %05d/%05d......' % (i + 1, len(image_file_list)))
        # if i > 6: break

    del dvpp
    del model


def yolov7_dvpp_inference_demo3():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/googlenet_dynamicbatch/googlenet_dynamicbatch_1_2_4_8_16_32_64_80_96_128.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus99999')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(model_path=model_path, input_isneed_malloc=False, device_id=device_id)
    dvpp = AclDVPP(model.stream)
    model.init()
    input()

    image_file_list = getAllImages(args.image_dir)
    for i, image_path in enumerate(image_file_list):
        if not is_running:
            break
        ret = dvpp.load_image(image_path)
        if ret != SUCCESS:
            # log_error('')
            continue
        resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
        # acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resize_out_dev,
        #               resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE) #ACL_MEMCPY_DEVICE_TO_DEVICE

        #############################################################
        # time_ = time.time()
        # model.execute()
        ret = model.execute_v2(resize_out_dev, resize_out_size)
        if ret != SUCCESS:
            log_error('inference {} failed!'.format(image_path))
            continue
        # print(f'device inference time cost:{(time.time() - time_)*1000} ms')
        ########################################################

        # data, result = model.process_output()
        data, result = model.process_output_ex(1)
        data = data[0]
        result = result[0][0]

        #######################################结果后处理#############################################
        # time_ = time.time()
        process = PostProcess(modelWidth, modelHeight, data, image_path)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
        # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
        log_info('process %05d/%05d......' % (i + 1, len(image_file_list)))
        # if i > 6: break

    del dvpp
    del model


'''
atc --model=yolov7x.onnx --framework=5 --output=yolov7x_dvpp_640_1_2_4_8 \
--input_shape="images:-1,3,640,640" --dynamic_batch_size="1,2,4,8" \
--soc_version=Ascend310P3 --insert_op_conf=aipp.cfg &

atc --model=yolov7x.onnx --framework=5 --output=yolov7x_rgb_640_1_2_4_8 \
--input_shape="images:-1,3,640,640" --dynamic_batch_size="1,2,4,8" \
--soc_version=Ascend310P3 &
'''


def yolov7_dvpp_dynamic_inference_demo():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_dvpp_640_1_2_4_8.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/googlenet_dynamicbatch/googlenet_dynamicbatch_1_2_4_8_16_32_64_80_96_128.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus00000000000000000')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(model_path=model_path, input_isneed_malloc=True, device_id=device_id)
    dvpp = AclDVPP(model.stream)
    model.init()
    input()

    image_file_list = getAllImages(args.image_dir)
    if True:
        infer_batch = random.randint(1, model.net_batch)
        # infer_batch = 1
        image_batch = []
        image_files = []
        offset = 0
        for i, image_path in enumerate(image_file_list):
            if not is_running:
                break

            ret = dvpp.load_image(image_path)
            if ret != SUCCESS:
                # log_error('')
                continue
            resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
            # image_batch.append([resize_out_dev, resize_out_size])
            acl.rt.memcpy(model.input_data[0]["buffer"] + offset, resize_out_size, resize_out_dev,
                          resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
            offset += resize_out_size
            image_files.append(image_path)
            if not (len(image_files) == infer_batch or i == len(image_file_list) - 1):  # infer
                continue
            infer_batch = len(image_files)

            # dvpp处理后的内存结果要及时拷贝出来，否则会覆盖
            # for j in range(infer_batch):
            #   acl.rt.memcpy(model.input_data[0]["buffer"] + j * image_batch[0][1], image_batch[0][1], image_batch[j][0],
            #          image_batch[0][1], ACL_MEMCPY_DEVICE_TO_DEVICE) #ACL_MEMCPY_DEVICE_TO_DEVICE
            #############################################################
            # time_ = time.time()
            # model.execute()
            ret = model.execute_dynamic_v1(batchsize=infer_batch)
            if ret != SUCCESS:
                log_error('inference {} failed!'.format(image_path))
                continue
            # print(f'device inference time cost:{(time.time() - time_)*1000} ms')
            ########################################################

            # data, result = model.process_output()
            data, result = model.process_output_ex(infer_batch)
            # data = data[0]
            # result = result[0][0]
            print(data[0].shape)
            print(result[0].shape)
            #######################################结果后处理#############################################
            for k in range(infer_batch):
                # time_ = time.time()
                process = PostProcess(modelWidth, modelHeight, data[0][k * model.one_output_data_size // 4:(
                                                                                                                   k + 1) * model.one_output_data_size // 4],
                                      image_files[k])
                process.getAllBox()
                process.getFinalBox()
                process.drawAllBox()
                process.save_visImage(
                    os.path.join(output_path, image_files[k].split('/')[-1].split('.')[0] + '_detect.jpg'))
                # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
                log_info('process %05d/%05d......' % (k + 1, infer_batch))
                # if i > 6: break

            infer_batch = random.randint(1, model.net_batch)
            offset = 0
            # infer_batch = 1
            image_batch = []
            image_files = []
    del dvpp
    del model


def yolov7_dvpp_dynamic_inference_demo1():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_dvpp_640_1_2_4_8.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/googlenet_dynamicbatch/googlenet_dynamicbatch_1_2_4_8_16_32_64_80_96_128.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus23232999')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(model_path=model_path, input_isneed_malloc=False, device_id=device_id)
    dvpp = AclDVPP()
    model.init()
    input()

    image_file_list = getAllImages(args.image_dir)
    if True:
        infer_batch = random.choice(model.batch_dic["batch"])
        image_files = []
        offset = 0
        input_dev, ret = acl.rt.malloc(infer_batch * model.one_input_data_size, ACL_MEM_MALLOC_HUGE_FIRST)
        for i, image_path in enumerate(image_file_list):
            if not is_running:  break

            ret = dvpp.load_image(image_path)
            if ret != SUCCESS:  continue

            resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
            acl.rt.memcpy(input_dev + offset, resize_out_size, resize_out_dev,
                          resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
            offset += resize_out_size
            image_files.append(image_path)
            if not (len(image_files) == infer_batch or i == len(image_file_list) - 1):  # infer
                continue
            infer_batch = len(image_files)
            if infer_batch not in model.batch_dic['batch']:
                if input_dev is not None:
                    ret = acl.rt.free(input_dev)
                    input_dev = None
                break

            ret = model.execute_dynamic_v2(input_dev=input_dev, input_size=resize_out_size * infer_batch,
                                           batchsize=infer_batch)
            if ret != SUCCESS:
                log_error('inference {} failed!'.format(image_path))
                continue

            data, result = model.process_output_ex(infer_batch)
            # data = data[0]
            # result = result[0][0]
            print(data[0].shape)
            print(result[0].shape)
            #######################################结果后处理#############################################
            for k in range(infer_batch):
                # time_ = time.time()
                process = PostProcess(modelWidth, modelHeight, data[0][k * model.one_output_data_size // 4:(
                                                                                                                   k + 1) * model.one_output_data_size // 4],
                                      image_files[k])
                process.getAllBox()
                process.getFinalBox()
                process.drawAllBox()
                process.save_visImage(
                    os.path.join(output_path, image_files[k].split('/')[-1].split('.')[0] + '_detect.jpg'))
                # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
                log_info('process %05d/%05d......' % (k + 1, infer_batch))
                # if i > 6: break

            infer_batch = random.choice(model.batch_dic["batch"])
            if input_dev is not None:
                ret = acl.rt.free(input_dev)
                input_dev, ret = acl.rt.malloc(infer_batch * model.one_input_data_size, ACL_MEM_MALLOC_HUGE_FIRST)
            offset = 0
            # infer_batch = 1
            image_batch = []
            image_files = []
    del dvpp
    del model


def yolov7_dvpp_batch_inference_demo1():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_8.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/googlenet_dynamicbatch/googlenet_dynamicbatch_1_2_4_8_16_32_64_80_96_128.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/classification/bus')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/image/pyAclliteDvpp.bus333')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(model_path=model_path, input_isneed_malloc=True, device_id=device_id)
    dvpp = AclDVPP()
    model.init()
    input()

    image_file_list = getAllImages(args.image_dir)
    if True:
        infer_batch = random.randint(1, model.net_batch)
        image_files = []
        offset = 0
        for i, image_path in enumerate(image_file_list):
            if not is_running:  break

            ret = dvpp.load_image(image_path)
            if ret != SUCCESS:  continue

            resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
            acl.rt.memcpy(model.input_data[0]["buffer"] + offset, resize_out_size, resize_out_dev,
                          resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE
            offset += resize_out_size
            image_files.append(image_path)
            if not (len(image_files) == infer_batch or i == len(image_file_list) - 1):  # infer
                continue
            infer_batch = len(image_files)

            ret = model.execute()
            if ret != SUCCESS:
                log_error('inference {} failed!'.format(image_path))
                continue

            data, result = model.process_output_ex(infer_batch)
            # data = data[0]
            # result = result[0][0]
            print(data[0].shape)
            print(result[0].shape)
            #######################################结果后处理#############################################
            for k in range(infer_batch):
                # time_ = time.time()
                process = PostProcess(modelWidth, modelHeight, data[0][k * model.one_output_data_size // 4:(
                                                                                                                   k + 1) * model.one_output_data_size // 4],
                                      image_files[k])
                process.getAllBox()
                process.getFinalBox()
                process.drawAllBox()
                process.save_visImage(
                    os.path.join(output_path, image_files[k].split('/')[-1].split('.')[0] + '_detect.jpg'))
                # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
                log_info('process %05d/%05d/%05d/%05d......' % (
                    k + 1, infer_batch, i - infer_batch + 1 + k, len(image_file_list)))
                # if i > 6: break

            infer_batch = random.randint(1, model.net_batch)
            offset = 0
            # infer_batch = 1
            image_batch = []
            image_files = []
    del dvpp
    del model


def yolov7_dvpp_inference_test():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference test")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_4.om')
    # parser.add_argument('--model', type=str,  required=False, default='/home/HwHiAiUser/GHL_workspace/yolov7-main/jpdw_12000.om')
    # parser.add_argument('--image_dir', type=str, required=False, default='/home/HwHiAiUser/GHL_workspace/data/hongqiao_airport')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/VOCdevkit/VOC2012/JPEGImages/')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/VOCdevkit/VOC2012/1000')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(device_id=device_id, model_path=model_path)
    dvpp = AclDVPP()
    model.init()
    image_file_list = getAllImages(args.image_dir)
    # input('Press [Enter] key to continue......')

    for k in range(100):
        if not is_running:
            break
        if k > 0:
            log_info('process %03d/%03d......' % (k + 1, 100))
        for i, image_path in enumerate(image_file_list):
            if not is_running:
                break
            ret = dvpp.load_image(image_path)
            if ret != SUCCESS:
                # log_error('')
                continue
            resize_out_dev, resize_out_size = dvpp.vpc_resize(modelWidth, modelHeight)
            acl.rt.memcpy(model.input_data[0]["buffer"], model.input_data[0]["size"], resize_out_dev,
                          resize_out_size, ACL_MEMCPY_DEVICE_TO_DEVICE)  # ACL_MEMCPY_DEVICE_TO_DEVICE

            model.execute()

            data, result = model.process_output()
            data = data[0]
            result = result[0][0]
            log_info('process %05d/%05d/%03d/%03d......' % (i + 1, len(image_file_list), k + 1, 100))
            #######################################结果后处理#############################################
            if k > 0:
                continue
            # time_ = time.time()
            process = PostProcess(modelWidth, modelHeight, data, image_path)
            process.getAllBox()
            process.getFinalBox()
            process.drawAllBox()
            process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
            # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
            # log_info('process %05d/%05d/%03d/%03d......' % (i+1, len(image_file_list), k+1, 100))
            # if i > 2: break

    del dvpp
    del model


def yolov7_rgb_inference_test():
    parser = argparse.ArgumentParser(description="Demo of yolov7 dvpp inference test")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_rgb_1.om')
    parser.add_argument('--image_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/VOCdevkit/VOC2012/JPEGImages/')
    parser.add_argument('--device', type=int, required=False, default=3)
    parser.add_argument('--output_dir', type=str, required=False,
                        default='/home/HwHiAiUser/GHL_workspace/data/VOCdevkit/VOC2012/JPEGImages_yolov7_rgb_detect12')

    # 返回parser对象
    args = parser.parse_args()
    device_id = args.device
    model_path = args.model
    output_path = args.output_dir
    if not os.path.exists(output_path): os.makedirs(output_path)

    soc_version = acl.get_soc_name()
    log_info('soc version is Ascend310P3') if soc_version == "Ascend310P3" else print('soc version is not Ascend310P3')
    modelWidth, modelHeight = 640, 640
    model = ACL_inference1(device_id=device_id, model_path=model_path)
    model.init()
    image_file_list = getAllImages(args.image_dir)
    input('Press [Enter] key to continue......')

    for k in range(100):
        for i, image_path in enumerate(image_file_list):
            if not is_running:
                break
            img_ = cv2.imread(image_path)
            if img_ is None:
                log_error('load image {} failed!'.format(image_path))
                continue

            img = preprocess(img_)
            # log_info(f'image preprocess time cost:{time.time() - time_}')
            model.load_input_data(img)
            model.execute()
            # data, result = model.process_output()
            data, result = model.process_output_ex()
            data = data[0]
            result = result[0][0]

            log_info('process %05d/%05d/%03d/%03d......' % (i + 1, len(image_file_list), k + 1, 100))
            # if not (k==0 and i%50==0): continue
            #######################################结果后处理#############################################

            # time_ = time.time()
            process = PostProcess(modelWidth, modelHeight, data, image_path)
            process.getAllBox()
            process.getFinalBox()
            process.drawAllBox()
            process.save_visImage(os.path.join(output_path, image_path.split('/')[-1].split('.')[0] + '_detect.jpg'))
            # log_info(f'post process cost:{(time.time() - time_)*1000} ms')
            # if i > 2: break

    del model


def AclDVPP_resize_test():
    image_dir = '/home/HwHiAiUser/GHL_workspace/data/image/classification/bus'
    model = ACL_inference1('/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om', True, 3)
    # dvpp = AclDVPP(stream = model.stream)
    # dvpp = AclDVPP(context = model.context)
    dvpp = AclDVPP()
    # model.init()
    size_list = [(640, 640), (960, 960), (480, 480), (32, 32), (48, 48), (1280, 768), (256, 128), (128, 64), \
                 (64, 96), (78, 56), (90, 34), (86, 38), (78, 96), (134, 322), (316, 316), (72, 84), \
                 (90, 76), (44, 48), (58, 52), (416, 416), (434, 496), (498, 364), (50, 100), (100, 50),
                 (68, 76)]  # ,(16, 16)]

    image_file_list = getAllImages(image_dir)
    # for size in size_list:
    for _ in range(100):
        for i, image_path in enumerate(image_file_list):
            if not is_running:
                break
            size = random.choice(size_list)
            ret = dvpp.load_image(image_path)
            if ret != SUCCESS:
                continue
            resize_out_dev, resize_out_size = dvpp.vpc_resize(size[0], size[1])
            log_info('size:(%03d, %03d), process %05d/%05d......' % (size[0], size[1], i + 1, len(image_file_list)))

    del dvpp
    del model


def yolov7_rgb_video_inference_demo():
    pass


def inference_demo1():
    modelWidth = 640
    modelHeight = 640
    time_ = time.time()
    image_path = '/home/HwHiAiUser/GHL_workspace/data/image/object_detection/horse.png'

    img_ = cv2.imread(image_path)
    # 预处理：resize，减均值和归一化
    img = img_ / 255.
    img = cv2.resize(img, (modelWidth, modelHeight))
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    img = img.astype(np.float32)
    print('input image shape:', img.shape)
    print(f'image preprocess time cost:{time.time() - time_}')

    # model_path = '/home/HwHiAiUser/GHL_workspace/model/cann/yolov7.om'
    # model_path = '/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om' # input yuv
    model_path = '/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_rgb_1.om'  # input rgb
    device_id = 3

    model = ACL_inference1(device_id)
    model.load_model(model_path)
    model.get_model_desc()
    model.gen_input_dataset()
    model.gen_output_dataset()

    time0 = time.time()
    model.load_input_data(img)
    print(f'data copy to device time cost:{time.time() - time0}')

    time1 = time.time()
    model.execute()
    print(f'device inference time cost:{time.time() - time1}')

    time2 = time.time()
    data, result = model.process_output()
    data = data[0]
    result = result[0][0]
    print(f'data copy to host time cost:{time.time() - time2}')

    model.unload_model()
    model.destroy_input_data()
    model.destroy_output_data()
    model.destory()

    time2 = time.time()
    process = PostProcess(modelWidth, modelHeight, data, image_path)
    process.getAllBox()
    process.getFinalBox()
    process.drawAllBox()
    process.save_visImage('/home/HwHiAiUser/GHL_workspace/inference_result/22222.jpg')
    print(f'post process cost:{time.time() - time2}')


# python3 acl_yolov7.py --device=3 --model=/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_16.om --inference_num=20
def get_parser():
    # 生成argparse对象
    parser = argparse.ArgumentParser(description="Demo of inference_time_test")
    # 添加需要的参数
    parser.add_argument('--model', type=str, required='/home/HwHiAiUser/GHL_workspace/yolov7-main/models/yolov7x_1.om',
                        default=None)
    parser.add_argument('--inference_num', type=int, required=False, default=20)
    parser.add_argument('--device', type=int, required=False, default=3)

    # 返回parser对象
    return parser.parse_args()


def inference_time_test():
    args = get_parser()
    model_path = args.model
    inference_num = args.inference_num
    device_id = args.device

    if inference_num < 1 or model_path is None or len(model_path) < 1 or device_id < 0:
        log_info('Usage: python acl_yolov7.py --model=your_model_file_path --inference_num=20 --device=3')
        return

    model = ACL_inference1(device_id)
    model.init()

    time1 = time.time()
    for _ in range(inference_num):
        model.execute()
    time2 = time.time()

    log_info(f'device {device_id} inference {inference_num}, total cost time:{time2 - time1} s, \
            average cost time:{(time2 - time1) / inference_num} s')

    model.destory()


# /home/HwHiAiUser/GHL_workspace/data/image/123
# 直接读取C/C++版本yolov7的输出结果，然后进行后处理，检测python版本的后处理是否正确
def test_post_processing():
    bin_dir = '/home/HwHiAiUser/GHL_workspace/data/image/123'
    result_save_dir = '/home/HwHiAiUser/GHL_workspace/data/image/123/cat'
    scr_pic_dir = '/home/HwHiAiUser/GHL_workspace/data/image/classification/cat'
    pic_num = 77
    modelWidth = 640
    modelHeight = 640
    # 25200

    for i in range(pic_num):
        result_bin = os.path.join(bin_dir, 'out_%d.bin' % i)
        src_pic = os.path.join(scr_pic_dir, '%06d.jpg' % i)
        if not os.path.exists(result_bin) or not os.path.exists(src_pic):
            print('out_%d.bin' % i, 'or', '%06d.jpg' % i, 'not exists')
            continue
        if False:
            with open(result_bin, 'rb') as fp:
                data = fp.read()

            # print('data length:', len(data))
            f_num = len(data) // 4
            assert f_num == 25200 * 85
            f_data = np.empty((f_num,), dtype=np.float32)
            for j in range(f_num):
                f_data[j] = struct.unpack('f', data[j * 4: (j + 1) * 4])[0]

        f_data = np.fromfile(result_bin, dtype=np.float32)

        print('process %02d/%02d......' % (i + 1, pic_num))
        process = PostProcess(modelWidth, modelHeight, f_data, src_pic)
        process.getAllBox()
        process.getFinalBox()
        process.drawAllBox()
        if not os.path.exists(result_save_dir): os.makedirs(result_save_dir)
        process.save_visImage(os.path.join(result_save_dir, 'python_%d.jpg' % i))


# Define signal handler function
def myHandler(signum, frame):
    print('I received signal, signum: ', signum)
    print("Now, it's the time")
    # exit()


def handlerExit(signum, frame):
    global is_running
    print('I received: ', signum)
    # os._exit(0)
    is_running = False


def handlerSignal():
    signal.signal(signal.SIGALRM, handlerExit)
    signal.signal(signal.SIGTSTP, handlerExit)
    signal.signal(signal.SIGINT, handlerExit)


def test_signal():
    i = 1
    # register signal.SIGALRM's handler 
    signal.signal(signal.SIGALRM, myHandler)
    # signal.alarm(3) # 3s后出发myHandler，如果在myHandler中调用exit()推出，那么整个程序会退出

    signal.signal(signal.SIGALRM, handlerExit)
    signal.signal(signal.SIGTSTP, handlerExit)
    signal.signal(signal.SIGINT, handlerExit)
    # signal.pause() 阻塞程序一段时间，然后会继续往下执行

    while is_running:
        print('{} Main thread is running......'.format(i))
        i += 1
        time.sleep(0.5)  # sleep 0.5s


def main():
    # yolov7_rgb_inference_demo()     # 对单张图片进行推理，输入rgb，模型中没有配置DVPP，保存可视化图片
    # 如果给定的输入是文件夹，那么对文件夹内的所有图片进行检测，并保存可视化图片
    # yolov7_rgb_video_inference_demo() # 对一个视频进行骤帧检测，将所有帧检测结果保存为视频文件

    # yolov7_dvpp_inference_demo()   # 待完成，其实就是预处理部分DVPP解码+resize，已经有转换好的配置静态AIPP模型,
    # 保存可视化图片

    # yolov7_dvpp_inference_demo1()
    # yolov7_dvpp_inference_demo2()
    # yolov7_dvpp_inference_demo3()
    # yolov7_dvpp_dynamic_inference_demo()
    yolov7_dvpp_dynamic_inference_demo1()
    # yolov7_dvpp_batch_inference_demo1()
    # yolov7_dvpp_inference_test()
    # yolov7_rgb_inference_test()
    # AclDVPP_resize_test()

    # yolov7_dvpp_video_inference_demo() # 对一个视频进行骤帧检测，将所有帧检测结果保存为视频文件

    # inference_demo1()
    # inference_time_test()
    # test_post_processing()
    # test_signal()
    pass


if __name__ == "__main__":
    handlerSignal()
    main()
