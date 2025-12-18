# -*- coding:utf-8 -*-
import acl
import numpy as np
from utils import *

class AclDVPP(object):
    def __init__(self, context = None, stream=None):
        self._run_mode, ret = acl.rt.get_run_mode()
        check_ret("acl.rt.get_run_mode", ret)
        self.context = context
        self.stream = stream
        self._dvpp_channel_desc = None
        self._resize_config = None
        self.resize_out_dev = None # 由该类自动进行管理, resize_out_dev的数据根据需要及时拷贝走
        self.jpegd_in_dev = None   # 由该类自动进行管理
        self.jpegd_out_dev = None  # 由该类自动进行管理, 数据根据需要及时拷贝走
        self.pic_desc = None
        self.resize_in_desc = None
        self.resize_out_desc = None
        self.jpegd_in_buffer_size = 0
        self.jpegd_out_buffer_size = 0
        self.resize_out_buffer_size = 0

        if self.stream is None:
            if self.context is None:
                # 得到当前的context aclrtGetCurrentContext
                self.context ,ret = acl.rt.get_context()
                check_ret("acl.rt.get_context", ret)
            # 创建stream
            self.stream, ret  = acl.rt.create_stream(self.context)
            check_ret("acl.rt.create_stream", ret)

        self.init_dvpp_resource()

    def init_dvpp_resource(self):
         if self._dvpp_channel_desc is None:
            self._dvpp_channel_desc = acl.media.dvpp_create_channel_desc()
            ret = acl.media.dvpp_create_channel(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_create_channel", ret)
            log_info('Init dvpp resource success.')
         if self.pic_desc is None:
            self.pic_desc = acl.media.dvpp_create_pic_desc()    
         if self._resize_config is None:
            self._resize_config = acl.media.dvpp_create_resize_config()
         if self.resize_in_desc is None:
            self.resize_in_desc = acl.media.dvpp_create_pic_desc()
         if self.resize_out_desc is None:
            self.resize_out_desc = acl.media.dvpp_create_pic_desc()
             
    def destroy_dvpp_resource(self):
        if self._dvpp_channel_desc:
            ret = acl.media.dvpp_destroy_channel(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_destroy_channel", ret)
            ret = acl.media.dvpp_destroy_channel_desc(self._dvpp_channel_desc)
            check_ret("acl.media.dvpp_destroy_channel_desc", ret)
            self._dvpp_channel_desc = None
            log_info('destroy dvpp resource success.')
    
    # 注意一定要判断，载入图片以及获取到的图片宽、高、通道是否正确；如果不能争取获取图片的宽、高、通道，
    # 那么后面的解码和resize得到结果也不是正确的，目标检测得到结果也不正确。有时候使用其他图像处理库获
    # 取宽、高、通道，再输入给模型，虽然能够正确获取，但是效率又低了。
    # 注意：acl.media.dvpp_jpeg_get_image_info对正常的jpg(jpeg)解码也可能失败
    def load_image(self, path):
        try:
            np_yuv = np.fromfile(path, dtype=np.byte)
        except:
            log_error('Load file {} failed!'.format(path))
            return FAILED

        self.in_buffer_size = np_yuv.itemsize * np_yuv.size
        self.np_jpg_ptr, self.bytes_data = numpy_2_ptr(np_yuv)
        self.width_src, self.height_src, self.channel, ret = \
            acl.media.dvpp_jpeg_get_image_info(self.np_jpg_ptr, self.in_buffer_size)
        if ret != SUCCESS:
            log_error('Get image [height width channel] failed:{}'.format(path))
            return FAILED
        
        return SUCCESS

    def gen_jpeg_pic_desc(self, width_src, height_src, w_align=16, h_align=2):
        align_width = ((width_src + w_align - 1) // w_align) * w_align
        align_height = ((height_src + h_align - 1) // h_align) * h_align
        out_buffer_size = (align_width * align_height * 3) // 2

        #print("[Dvpp] pic desc = {},{},{}".format( align_width, align_height, out_buffer_size))
        if self.jpegd_out_dev is None:
            self.jpegd_out_dev, ret = acl.media.dvpp_malloc(out_buffer_size)
            check_ret('acl.media.dvpp_malloc(out_buffer_size)', ret)
            self.jpegd_out_buffer_size = out_buffer_size
        else:
            if out_buffer_size > self.jpegd_out_buffer_size:
                ret = acl.rt.free(self.jpegd_out_dev)
                check_ret('acl.rt.free(self.jpegd_out_dev)', ret)
                self.jpegd_out_dev, ret = acl.media.dvpp_malloc(out_buffer_size)
                check_ret('acl.media.dvpp_malloc(out_buffer_size)', ret)
                self.jpegd_out_buffer_size = out_buffer_size
            
        acl.media.dvpp_set_pic_desc_data(self.pic_desc, self.jpegd_out_dev)
        acl.media.dvpp_set_pic_desc_size(self.pic_desc, out_buffer_size)
        acl.media.dvpp_set_pic_desc_format(self.pic_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(self.pic_desc, width_src)
        acl.media.dvpp_set_pic_desc_height(self.pic_desc, height_src)
        acl.media.dvpp_set_pic_desc_width_stride(self.pic_desc, align_width)
        acl.media.dvpp_set_pic_desc_height_stride(self.pic_desc, align_height)

        return out_buffer_size

    # jpg jpeg -> yuv
    def process_jpeg_dec(self):
        #np_yuv = np.fromfile(path, dtype=np.byte)
        #in_buffer_size = np_yuv.itemsize * np_yuv.size
        #np_jpg_ptr, bytes_data = numpy_2_ptr(np_yuv)
        #width_src, height_src, channel, ret = \
         #   acl.media.dvpp_jpeg_get_image_info(np_jpg_ptr, in_buffer_size)
        if self.jpegd_in_dev is None:
            self.jpegd_in_dev, ret = acl.media.dvpp_malloc(self.in_buffer_size)
            check_ret("acl.media.dvpp_malloc", ret)
            self.jpegd_in_buffer_size = self.in_buffer_size
        else:
            if self.in_buffer_size > self.jpegd_in_buffer_size:
                ret = acl.rt.free(self.jpegd_in_dev)
                check_ret('acl_rt.free(self.jpegd_in_dev)', ret)
                self.jpegd_in_dev, ret = acl.media.dvpp_malloc(self.in_buffer_size)
                check_ret("acl.media.dvpp_malloc", ret)
                self.jpegd_in_buffer_size = self.in_buffer_size
        
        ret = acl.rt.memcpy(self.jpegd_in_dev, self.in_buffer_size, self.np_jpg_ptr,
                            self.in_buffer_size, ACL_MEMCPY_HOST_TO_DEVICE)
        check_ret("acl.rt.memcpy", ret)

        w_align, h_align = 128, 16
        out_buffer_size = self.gen_jpeg_pic_desc(self.width_src, self.height_src, w_align, h_align)
        ret = acl.media.dvpp_jpeg_decode_async(self._dvpp_channel_desc,
                                               self.jpegd_in_dev, self.in_buffer_size,
                                               self.pic_desc,
                                               self.stream)
        check_ret("acl.media.dvpp_jpeg_decode_async", ret)
        ret = acl.rt.synchronize_stream(self.stream)
        check_ret("acl.rt.synchronize_stream", ret)

        decode_out_w = acl.media.dvpp_get_pic_desc_width(self.pic_desc)
        decode_out_h = acl.media.dvpp_get_pic_desc_height(self.pic_desc)
        #print('decode yuv image width = {}, height = {}'.format(decode_out_w, decode_out_h))
        return self.jpegd_out_dev, out_buffer_size, decode_out_w, decode_out_h

    def gen_input_tensor_desc(self, input_dev_buffer, temp_width, temp_height):
        decode_out_width = ((temp_width + 127) // 128) * 128
        decode_out_height = ((temp_height + 15) // 16) * 16
        decode_out_buffer_size = decode_out_width * decode_out_height * 3 // 2
        
        # 设置图片描述的属性参数
        acl.media.dvpp_set_pic_desc_data(self.resize_in_desc, input_dev_buffer)
        acl.media.dvpp_set_pic_desc_format(self.resize_in_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(self.resize_in_desc, temp_width)
        acl.media.dvpp_set_pic_desc_height(self.resize_in_desc, temp_height)
        acl.media.dvpp_set_pic_desc_width_stride(self.resize_in_desc, decode_out_width)
        acl.media.dvpp_set_pic_desc_height_stride(self.resize_in_desc, decode_out_height)
        acl.media.dvpp_set_pic_desc_size(self.resize_in_desc, decode_out_buffer_size)
        return decode_out_buffer_size

    def gen_output_tensor_desc(self, model_width, model_height):
        # 这里应该width 16字节对齐，height 2字节对齐，自己修改一下
        # 一般模型的输入高宽是16的倍数，那么以下这样处理也没什么影响
        '''
        if model_height % 2 or model_width % 2:
            raise Exception("[Dvpp] output width={} or height={} is odd".format(model_width, model_height))
        decode_out_width = model_width
        decode_out_height = model_height
        decode_out_buffer_size = decode_out_width * decode_out_height * 3 // 2
        '''
        align_width = ((model_width + 15) // 16) * 16
        align_height = ((model_height + 1) // 2) * 2
        decode_out_buffer_size = (align_width * align_height * 3) // 2

        if self.resize_out_dev is None:
            self.resize_out_dev, ret = acl.media.dvpp_malloc(decode_out_buffer_size)
            check_ret("acl.media.dvpp_malloc", ret)
            self.resize_out_buffer_size = decode_out_buffer_size
        else:
            if decode_out_buffer_size > self.resize_out_buffer_size:
                ret = acl.rt.free(self.resize_out_dev)
                check_ret('ret = acl.rt.free(self.resize_out_dev)', ret)
                self.resize_out_dev, ret = acl.media.dvpp_malloc(decode_out_buffer_size)
                check_ret("acl.media.dvpp_malloc", ret)
                self.resize_out_buffer_size = decode_out_buffer_size

        # 设置图片描述的属性参数
        acl.media.dvpp_set_pic_desc_data(self.resize_out_desc, self.resize_out_dev)
        acl.media.dvpp_set_pic_desc_format(self.resize_out_desc, PIXEL_FORMAT_YUV_SEMIPLANAR_420)
        acl.media.dvpp_set_pic_desc_width(self.resize_out_desc, model_width)
        acl.media.dvpp_set_pic_desc_height(self.resize_out_desc, model_height)
        acl.media.dvpp_set_pic_desc_width_stride(self.resize_out_desc, align_width)
        acl.media.dvpp_set_pic_desc_height_stride(self.resize_out_desc, align_height)
        acl.media.dvpp_set_pic_desc_size(self.resize_out_desc, decode_out_buffer_size)
        return decode_out_buffer_size

    # yuv->yuv, resize
    def process_vpc_resize(self, input_dev, input_w, input_h, model_w = 640, model_h = 640):
        self.gen_input_tensor_desc(input_dev, input_w, input_h)
        resize_out_size = self.gen_output_tensor_desc(model_w, model_h)
        ret = acl.media.dvpp_vpc_resize_async(self._dvpp_channel_desc,
                                              self.resize_in_desc,
                                              self.resize_out_desc,
                                              self._resize_config,
                                              self.stream)
        check_ret("acl.media.dvpp_vpc_resize_async", ret)
        ret = acl.rt.synchronize_stream(self.stream)
        check_ret("acl.rt.synchronize_stream", ret)
        
        # resize_out_size为对齐后的大小，很明显resize_out_size >= model_w * model_h * 3 // 2
        #assert resize_out_size == model_w * model_h * 3 // 2
        
        return self.resize_out_dev, resize_out_size

    def vpc_resize(self, model_w = 640, model_h = 640):
        jpegd_out_dev, out_buffer_size, decode_out_w, decode_out_h = self.process_jpeg_dec()
        return self.process_vpc_resize(jpegd_out_dev, decode_out_w, decode_out_h, model_w, model_h)

    def destroy(self):
        if self.jpegd_in_dev:
            ret = acl.rt.free(self.jpegd_in_dev)
            check_ret('acl.rt.free(self.jpegd_in_dev)', ret)
            self.jpegd_in_dev = None
        if self.jpegd_out_dev:
            ret = acl.rt.free(self.jpegd_out_dev)
            check_ret('acl.rt.free(self.jpegd_out_dev)', ret)
            self.jpegd_out_dev = None
        if self.resize_out_dev:
            ret = acl.rt.free(self.resize_out_dev)
            check_ret('acl.rt.free(self.resize_out_dev)', ret)
            self.resize_out_dev = None
        if self._resize_config:
            acl.media.dvpp_destroy_resize_config(self._resize_config)
            self._resize_config = None
        if self.pic_desc:
            ret = acl.media.dvpp_destroy_pic_desc(self.pic_desc)
            check_ret("acl.media.dvpp_destroy_pic_desc(self.pic_desc)", ret)
            self.pic_desc = None
        if self.resize_in_desc:
            ret = acl.media.dvpp_destroy_pic_desc(self.resize_in_desc)
            check_ret("acl.media.dvpp_destroy_pic_desc(self.resize_in_desc)", ret)
            self.resize_in_desc = None
        if self.resize_out_desc:
            ret = acl.media.dvpp_destroy_pic_desc(self.resize_out_desc)
            check_ret("acl.media.dvpp_destroy_pic_desc(self.resize_out_desc)", ret)
            self.resize_out_desc = None
        self.destroy_dvpp_resource() 

    def __del__(self):
        self.destroy()
