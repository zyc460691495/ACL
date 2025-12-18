# -*- coding:utf-8 -*-
import os
import sys
import acl
import cv2
import cv2 as cv
import time
import struct
import argparse
import numpy as np
from postprocess import PostProcess
from utils import *

PIXEL_FORMAT_YUV_SEMIPLANAR_420 = 1  # YUV420SP NV12 8bit

class ACL_inference1(object):
    def __init__(self, device_id):
        self.device_id = device_id
        self._run_mode, ret = acl.rt.get_run_mode()
        check_ret("acl.rt.get_run_mode", ret)
        ret = acl.init()
        check_ret("acl.init", ret)
        ret = acl.rt.set_device(self.device_id)
        check_ret("acl.rt.set_device", ret)
        self.context, ret = acl.rt.create_context(self.device_id)
        check_ret("acl.rt.create_context", ret)
        self.stream, ret  = acl.rt.create_stream(self.context)
        check_ret("acl.rt.create_stream", ret)
        self.init = True
        log_info("Init resource success")

        self._load_type = 0
        self.model_id = None
        self.model_desc = None
        self.load_input_dataset = None
        self.load_output_dataset = None
        self.input_data = []
        self.output_data = []
 
    def load_model(self, model_path):
        if not os.path.isfile(model_path):
            log_error("model_path failed, please check. model_path=%s" % model_path)
            return FAILED
        
        if self._load_type == 0:
            self.model_id, ret = acl.mdl.load_from_file(model_path)
            check_ret("acl.mdl.load_from_file", ret)
        elif self._load_type == 1:
            with open(model_path, "rb") as f:
                om_bytes = f.read()
            if om_bytes:
                ptr = acl.util.bytes_to_ptr(om_bytes)
                self.model_id, ret = acl.mdl.load_from_mem(ptr, len(om_bytes))
                check_ret("acl.mdl.load_from_mem", ret)
            else:
                log_error(
                    "model_context is null, please check. model_path=%s" % model_path)
                return FAILED
        else:
            log_error(
                "load_type is not in 0 or 1, please check. load_type=%d" % self._load_type)
            return FAILED
        
        return SUCCESS
 
    def get_model_desc(self):
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        check_ret("acl.mdl.get_desc", ret)
        return SUCCESS
        
    def gen_output_dataset(self):
        self.load_output_dataset = acl.mdl.create_dataset()
        output_size = acl.mdl.get_num_outputs(self.model_desc)

        for i in range(output_size):
            buffer_size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_ONLY)
            check_ret("acl.rt.malloc", ret)
            data = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(self.load_output_dataset, data)
            if ret:
                acl.rt.free(buffer)
                acl.destroy_data_buffer(data)
                check_ret("acl.destroy_data_buffer", ret)

            self.output_data.append({"buffer": buffer, "size": buffer_size})
 
    def gen_input_dataset(self):
        self.load_input_dataset = acl.mdl.create_dataset()
        input_size = acl.mdl.get_num_inputs(self.model_desc)

        for i in range(input_size):
            buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_HUGE_ONLY)
            check_ret("acl.rt.malloc", ret)
            data = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
            if ret:
                acl.rt.free(buffer)
                acl.destroy_data_buffer(data)
                check_ret("acl.destroy_data_buffer", ret)

            self.input_data.append({"buffer": buffer, "size": buffer_size})
            print('input', i, 'size:', buffer_size)
 
    def process_output(self):
        NPY_BYTE = 1
        inference_data = []
        inference_result = []
        for i, item in enumerate(self.output_data):
            dims = acl.mdl.get_output_dims(self.model_desc, i)
            #shape = tuple(dims[i]["dims"])
            shape = tuple(dims[0]["dims"])
            buffer_host, ret = acl.rt.malloc_host(self.output_data[i]["size"])

            #print('output', i, 'dims:', dims)
            #print('dims shape:', shape)
            #print('output', i, 'size:', self.output_data[i]["size"])

            # 将推理输出数据从Device传输到Host。
            acl.rt.memcpy(buffer_host, self.output_data[i]["size"], self.output_data[i]["buffer"],
                          self.output_data[i]["size"], ACL_MEMCPY_DEVICE_TO_HOST)
            
            #bytes_out = acl.util.ptr_to_bytes(buffer_host, self.output_data[i]["size"])
            #data = np.frombuffer(bytes_out, dtype=np.float32)
            #if "ptr_to_bytes" in dir(acl.util):
             #   bytes_data = acl.util.ptr_to_bytes(buffer_host, self.output_data[i]["size"])
              #  result = np.frombuffer(bytes_data, dtype=np.byte)
            #else:
             #   result = acl.util.ptr_to_numpy(buffer_host, (self.output_data[i]["size"],), NPY_BYTE)

            #tuple_st = struct.unpack("%df"%(25200*85), bytearray(result))   # 85 classes
            #tuple_st = struct.unpack("2016000f", bytearray(result))         # 10 classes
            #tuple_st = struct.unpack("8064000", bytearray(result))
            #vals = np.array(tuple_st).flatten()
            #data = np.array(tuple_st)

            if "ptr_to_bytes" in dir(acl.util):
                bytes_out = acl.util.ptr_to_bytes(buffer_host, self.output_data[i]["size"])
                data = np.frombuffer(bytes_out, dtype=np.float32)
                reshape_data = data.reshape(shape) 
            else:
                NPY_FLOAT32 = 11
                #reshape_data = acl.util.ptr_to_numpy(buffer_host, shape, NPY_FLOAT32)
                data = acl.util.ptr_to_numpy(buffer_host, (self.output_data[i]["size"], ), NPY_FLOAT32)
                reshape_data = data.reshape(shape)

            #print('data.shape:', data.shape, ', data:', data[:85])
            #input('Press press [Enter] key to continue...')
            reshape_data = data.reshape(shape) 
            inference_data.append(data)
            inference_result.append(reshape_data)
            #print('output', i, 'shape:', reshape_data.shape)

        return inference_data, inference_result
 
    def load_input_data(self, img):
        bytes_data = img.tobytes()
        np_ptr = acl.util.bytes_to_ptr(bytes_data)
        acl.rt.memcpy(self.input_data[0]["buffer"], self.input_data[0]["size"], np_ptr,
                      self.input_data[0]["size"], ACL_MEMCPY_HOST_TO_DEVICE)
 
    def execute(self):
        ret = acl.mdl.execute(self.model_id, self.load_input_dataset, self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Execute model failed for acl.mdl.execute error, ret = ", ret)
 
    def unload_model(self):
        if self.model_id:
            ret = acl.mdl.unload(self.model_id)
            if ret != ACL_SUCCESS:
                log_info("acl.mdl.unload error, ret = ", ret)
            self.model_id = None

        if self.model_desc:
            ret = acl.mdl.destroy_desc(self.model_desc)
            if ret != ACL_SUCCESS:
                log_info("acl.mdl.destroy_desc error, ret = ", ret)
            self.model_desc = None

    def destroy_input_data(self):
        for i in range(len(self.input_data)):
            if self.input_data[i]['buffer']:
                acl.rt.free(self.input_data[i]['buffer'])
                self.input_data[i]['buffer'] = None
        self.input_data =[]
        
        if self.load_input_dataset is None:
            return 
        
        input_num = acl.mdl.get_dataset_num_buffers(self.load_input_dataset)
        for i in range(input_num):
            data_buf = acl.mdl.get_dataset_buffer(self.load_input_dataset, i)
            if data_buf:
                #data = acl.get_data_buffer_addr(data_buf)
                #if data:
                 #   acl.rt.free(data)
                ret = acl.destroy_data_buffer(data_buf)
                if ret != ACL_SUCCESS:
                    log_error("Destroy data buffer error, ret = ", ret)

        ret = acl.mdl.destroy_dataset(self.load_input_dataset)
        if ret != ACL_SUCCESS:
            log_error("Destroy data buffer error, ret = ", ret)
        self.load_input_dataset = None

    def destroy_output_data(self):
        for i in range(len(self.output_data)):
            if self.output_data[i]['buffer']:
                acl.rt.free(self.output_data[i]['buffer'])
                self.output_data[i]['buffer'] = None
        self.output_data = []
        
        if self.load_output_dataset is None:
            return 
        
        output_num = acl.mdl.get_dataset_num_buffers(self.load_output_dataset)
        for i in range(output_num):
            data_buf = acl.mdl.get_dataset_buffer(self.load_output_dataset, i)
            if data_buf:
                #data = acl.get_data_buffer_addr(data_buf)
                #if data:
                 #   acl.rt.free(data)
                ret = acl.destroy_data_buffer(data_buf)
                if ret != ACL_SUCCESS:
                    log_error("Destroy data buffer error, ret = ", ret)

        ret = acl.mdl.destroy_dataset(self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Destroy data buffer error, ret = ", ret)
        self.load_output_dataset = None

    def destroy(self):
        if self.stream:
            ret = acl.rt.destroy_stream(self.stream)
            self.stream = None
        if self.context:
            acl.rt.destroy_context(self.context)
            self.context = None
        if self.init:
            acl.rt.reset_device(self.device_id)
            acl.finalize()
            self.init = False
        log_info("Release acl resource success")

    def __del__(self):
        self.unload_model()
        self.destroy_input_data()
        self.destroy_output_data()
        self.destroy()

    def output_model_info(self):
        output_buffer_num = acl.mdl.get_dataset_num_buffers(self.load_output_dataset)
        input_buffer_num = acl.mdl.get_dataset_num_buffers(self.load_input_dataset)
        output_num = acl.mdl.get_num_outputs(self.model_desc)
        input_num = acl.mdl.get_num_inputs(self.model_desc)
        
        for i in range(output_num):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            name = acl.mdl.get_output_name_by_index(self.model_desc, i)

        for i in range(input_num):
            size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            name = acl.mdl.get_input_name_by_index(self.model_desc, i)

        dynamicIdx, ret = acl.mdl.get_input_index_by_name(self.model_desc, "ascend_mbatch_shape_data")
        if ret == ACL_SUCCESS:
            dataLen = acl.mdl.get_input_size_by_index(self.model_desc, dynamicIdx)

        for i in range(input_buffer_num):
            buf = acl.mdl.get_dataset_buffer(self.load_input_dataset, i)
            data = acl.get_data_buffer_addr(buf)
            size = int(acl.get_data_buffer_size(buf))
        
        for i in range(output_buffer_num):
            buf = acl.mdl.get_dataset_buffer(self.load_output_dataset, i)
            data = acl.get_data_buffer_addr(buf)
            size = int(acl.get_data_buffer_size(buf))

class AclDVPP(object):
    def __init__(self, stream, model_w = 640, model_h = 640):
        self._run_mode, ret = acl.rt.get_run_mode()
        check_ret("acl.rt.get_run_mode", ret)
        self.stream = stream
        self._model_input_width = model_w
        self._model_input_height = model_h
        self._dvpp_channel_desc = None
        self._resize_config = None
        self.resize_out_dev = None
        self.init_dvpp_resource()

    def init_dvpp_resource(self):
         if self._dvpp_channel_desc is None:
            self._dvpp_channel_desc = acl.media.dvpp_create_channel_desc()
            ret = acl.media.dvpp_create_channel(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_create_channel", ret)
             
    def destroy_dvpp_resource(self):
        if self._dvpp_channel_desc:
            ret = acl.media.dvpp_destroy_channel(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_destroy_channel", ret)
            ret = acl.media.dvpp_destroy_channel_desc(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_destroy_channel_desc", ret)
            self._dvpp_channel_desc = None
            print('destroy dvpp resource success.')
    
    def gen_jpeg_pic_desc(self, width_src, height_src, w_align=16, h_align=2):
        align_width = ((width_src + w_align - 1) // w_align) * w_align
        align_height = ((height_src + h_align - 1) // h_align) * h_align
        out_buffer_size = (align_width * align_height * 3) // 2

        pic_desc = acl.media.dvpp_create_pic_desc()    
        #print("[Dvpp] pic desc = {},{},{}".format( align_width, align_height, out_buffer_size))
        out_dev, ret = acl.media.dvpp_malloc(out_buffer_size)
        check_ret("acl.media.dvpp_malloc", ret)
        acl.media.dvpp_set_pic_desc_data(pic_desc, out_dev)
        acl.media.dvpp_set_pic_desc_size(pic_desc, out_buffer_size)
        acl.media.dvpp_set_pic_desc_format(pic_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(pic_desc, width_src)
        acl.media.dvpp_set_pic_desc_height(pic_desc, height_src)
        acl.media.dvpp_set_pic_desc_width_stride(pic_desc, align_width)
        acl.media.dvpp_set_pic_desc_height_stride(pic_desc, align_height)

        return pic_desc, out_dev, out_buffer_size

    # jpg jpeg -> yuv
    def process_jpeg_dec(self, path):
        np_yuv = np.fromfile(path, dtype=np.byte)
        in_buffer_size = np_yuv.itemsize * np_yuv.size
        np_jpg_ptr, bytes_data = numpy_2_ptr(np_yuv)
        in_dev, ret = acl.media.dvpp_malloc(in_buffer_size)
        check_ret("acl.media.dvpp_malloc", ret)
        ret = acl.rt.memcpy(in_dev, in_buffer_size, np_jpg_ptr,
                            in_buffer_size, ACL_MEMCPY_HOST_TO_DEVICE)
        check_ret("acl.rt.memcpy", ret)

        width_src, height_src, channel, ret = \
            acl.media.dvpp_jpeg_get_image_info(np_jpg_ptr, in_buffer_size)
        print("width_src = {}, height_src = {}, channel_src = {}\n".format(
                width_src, height_src, channel))

        w_align, h_align = 128, 16

        print('[Dvpp] jpeg decode set picture description')
        pic_desc, out_dev, out_buffer_size = self.gen_jpeg_pic_desc(width_src, height_src,
                                                                    w_align, h_align)
        ret = acl.media.dvpp_jpeg_decode_async(self._dvpp_channel_desc,
                                               in_dev, in_buffer_size,
                                               pic_desc,
                                               self.stream)
        check_ret("acl.media.dvpp_jpeg_decode_async", ret)
        ret = acl.rt.synchronize_stream(self.stream)
        check_ret("acl.rt.synchronize_stream", ret)
        print('[Dvpp] jpeg decode success')

        decode_out_w = acl.media.dvpp_get_pic_desc_width(pic_desc)
        decode_out_h = acl.media.dvpp_get_pic_desc_height(pic_desc)
        #print('decode yuv image width = {}, height = {}'.format(decode_out_w, decode_out_h))

        acl.rt.free(in_dev)
        #acl.rt.free(out_dev)
        ret = acl.media.dvpp_destroy_pic_desc(pic_desc)
        check_ret("acl.media.dvpp_destroy_pic_desc", ret)

        return out_dev, out_buffer_size, decode_out_w, decode_out_h

    def gen_tensor_desc(self, temp_buffer, temp_width, temp_height, flag=True):
        if flag:
            decode_out_width = ((temp_width + 127) // 128) * 128
            decode_out_height = ((temp_height + 15) // 16) * 16
        else:
            # 这里应该width 16字节对齐，height 2字节对齐，自己修改一下
            # 一般模型的输入高宽是16的倍数，那么以下这样处理也没什么影响
            if temp_height % 2 or temp_width % 2:
                raise Exception("[Dvpp] output width={} or height={} is odd"
                                .format(temp_width, temp_height))
            decode_out_width = temp_width
            decode_out_height = temp_height

        decode_out_buffer_size = decode_out_width * decode_out_height * 3 // 2
        if temp_buffer is None:
            temp_buffer, result = acl.media.dvpp_malloc(decode_out_buffer_size)
            check_ret("acl.media.dvpp_malloc", result)

        temp_desc = acl.media.dvpp_create_pic_desc()
        # 设置图片描述的属性参数
        acl.media.dvpp_set_pic_desc_data(temp_desc, temp_buffer)
        acl.media.dvpp_set_pic_desc_format(temp_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(temp_desc, temp_width)
        acl.media.dvpp_set_pic_desc_height(temp_desc, temp_height)
        acl.media.dvpp_set_pic_desc_width_stride(temp_desc, decode_out_width)
        acl.media.dvpp_set_pic_desc_height_stride(temp_desc, decode_out_height)
        acl.media.dvpp_set_pic_desc_size(temp_desc, decode_out_buffer_size)
        return temp_desc, temp_buffer, decode_out_buffer_size

    # yuv->yuv, resize
    def process_vpc_resize(self, input_dev, input_w, input_h):
        if not self._resize_config:
            self._resize_config = acl.media.dvpp_create_resize_config()

        resize_input_desc, input_dev, resize_in_size = \
            self.gen_tensor_desc(input_dev, input_w, input_h)
        
        
        resize_output_desc, self.resize_out_dev, resize_out_size = \
            self.gen_tensor_desc(self.resize_out_dev,
                                 self._model_input_width,
                                 self._model_input_height,
                                 flag=False)

        ret = acl.media.dvpp_vpc_resize_async(self._dvpp_channel_desc,
                                              resize_input_desc,
                                              resize_output_desc,
                                              self._resize_config,
                                              self.stream)
        check_ret("acl.media.dvpp_vpc_resize_async", ret)

        ret = acl.rt.synchronize_stream(self.stream)
        check_ret("acl.rt.synchronize_stream", ret)
        
        ret = acl.rt.free(input_dev)
        check_ret('acl.rt.free(input_dev)', ret)
        acl.media.dvpp_destroy_pic_desc(resize_input_desc)
        acl.media.dvpp_destroy_pic_desc(resize_output_desc)

        assert resize_out_size == self._model_input_width * self._model_input_height * 3 // 2
        return self.resize_out_dev, resize_out_size

    def destroy(self):
        if self.resize_out_dev:
            acl.rt.free(self.resize_out_dev)
            self.resize_out_dev = None
        if self._resize_config:
            acl.media.dvpp_destroy_resize_config(self._resize_config)
            self._resize_config = None
        self.destroy_dvpp_resource() 

    def __del__(self):
        self.destroy()
