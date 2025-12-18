# -*- coding:utf-8 -*-
import acl
from utils import *

'''
    1 一般数据在cpu端就绪后，需要拷贝到模型输入缓冲区中（device端）
    2 有些情况，处理好的数据已经在device端，此时可以将数据buffer直接作为模型推理的数据，不需要拷贝
    3 batch推理情况下将数据拷贝到模型输入缓冲区（device端），因为实际中都是单个数据进行预处理，不管预处理后的
      数据在host端还是在device端，需要将其整合到一段device buffer中
    4 不管是静态batchsize还是动态batchsize，输入缓冲区都是按照模型转换时设置的最大batchsize进行分配输入内存。
      【静态batchsize】
        对于图像分类模型，目标检测如yolo模型，输入和输出都是1个；
      【动态batchsize】
        对于图像分类模型，目标检测如yolo模型，输入数量为2，输出是1；第0个输入是模型的真实输入，第1个输入是模型
        推理时实际batchsize大小，这个在推理前进行设置。动态batchsize输入缓冲区大小设置为最大batchsize个输入量
        注意：动态batchsize大小值必须在模型转换时设置的多个batchsize中
    5 如果推理时，实际样本小于最大batchsize，静态batch推理和动态batch推理都能应付。但是静态batch推理时消耗的资
       源依然是batch个样本推理时的资源，结果取实际个样本的推理结果即可；但是动态batch推理时，消耗的资源就是实际
       个样本的量，节省资源
    6 不管是动态batch，还是静态batch，后处理逻辑，都一样。
    '''


class ACL_inference1(object):
    def __init__(self, model_path=None, input_isneed_malloc=True, acl_init=True, device_id=0):
        self.acl_init = acl_init
        self.device_id = device_id
        # 仅仅对于输入数据已经直接都在device端了，input_isneed_malloc为false；
        self.input_isneed_malloc = input_isneed_malloc
        self._run_mode, ret = acl.rt.get_run_mode()
        check_ret("acl.rt.get_run_mode", ret)
        if self.acl_init:
            ret = acl.init()
            check_ret("acl.init", ret)
        ret = acl.rt.set_device(self.device_id)
        check_ret("acl.rt.set_device", ret)
        self.context, ret = acl.rt.create_context(self.device_id)
        check_ret("acl.rt.create_context", ret)
        self.stream, ret = acl.rt.create_stream(self.context)
        check_ret("acl.rt.create_stream", ret)
        log_info("Init resource success")

        self.ACL_MEM_MALLOC_HUGE_FIRST = ACL_MEM_MALLOC_HUGE_FIRST  # 优先申请大页内存，如果大页内存不够，则使用普通页的内存。
        self.ACL_MEM_MALLOC_NORMAL_ONLY = ACL_MEM_MALLOC_NORMAL_ONLY  # 仅申请普通页
        self.ACL_MEM_MALLOC_HUGE_ONLY = ACL_MEM_MALLOC_HUGE_ONLY  # 仅申请大页，如果大页内存不够，则返回错误

        self.ACL_MEMCPY_HOST_TO_DEVICE = ACL_MEMCPY_HOST_TO_DEVICE
        self.ACL_MEMCPY_DEVICE_TO_HOST = ACL_MEMCPY_DEVICE_TO_HOST
        self.ACL_MEMCPY_HOST_TO_HOST = ACL_MEMCPY_HOST_TO_HOST
        self.ACL_MEMCPY_DEVICE_TO_DEVICE = ACL_MEMCPY_DEVICE_TO_DEVICE

        self._load_type = 0
        self.model_path = model_path
        self.model_id = None
        self.model_desc = None
        self.load_input_dataset = None
        self.load_output_dataset = None
        self.input_data = []
        self.output_data = []
        self.is_init = True
        self.dynamic_buf = {}
        self.isFirst_time = True

    def init(self):
        self.load_model()
        self.get_model_desc()
        self.gen_input_dataset()
        self.gen_output_dataset()
        self.get_input_info()
        self.get_output_info()
        self.get_dynamic_batch_info()

    def load_model(self):
        if not os.path.isfile(self.model_path):
            log_error(
                "model_path failed, please check. model_path=%s" % self.model_path)
            return FAILED
        log_info('Load model success.')

        if self._load_type == 0:
            self.model_id, ret = acl.mdl.load_from_file(self.model_path)
            check_ret("acl.mdl.load_from_file", ret)
        elif self._load_type == 1:
            with open(self.model_path, "rb") as f:
                om_bytes = f.read()
            if om_bytes:
                ptr = acl.util.bytes_to_ptr(om_bytes)
                self.model_id, ret = acl.mdl.load_from_mem(ptr, len(om_bytes))
                check_ret("acl.mdl.load_from_mem", ret)
            else:
                log_error(
                    "model_context is null, please check. model_path=%s" % self.model_path)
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
        log_info('Get model desc success.')
        return SUCCESS

    def gen_output_dataset(self):
        self.load_output_dataset = acl.mdl.create_dataset()
        # 获取模型输出的数量。
        output_size = acl.mdl.get_num_outputs(self.model_desc)
        # print('ouput num:', output_size)

        # 循环为每个输出申请内存，并将每个输出添加到aclmdlDataset类型的数据中。
        for i in range(output_size):
            buffer_size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            # 申请输出内存。
            buffer, ret = acl.rt.malloc(buffer_size, self.ACL_MEM_MALLOC_HUGE_ONLY)
            check_ret("acl.rt.malloc", ret)
            data = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(self.load_output_dataset, data)
            if ret:
                acl.rt.free(buffer)
                acl.destroy_data_buffer(data)
                check_ret("acl.destroy_data_buffer", ret)

            self.output_data.append({"buffer": buffer, "size": buffer_size})
            # print('output', i, 'size:', buffer_size)
        log_info('Gen output dataset success.')

    # 得到模型输入张量信息
    def get_input_info(self):
        self.input_dims = acl.mdl.get_input_dims(self.model_desc, 0)
        self.input_shape = tuple(self.input_dims[0]["dims"])
        self.input_data_size = self.input_data[0]["size"]
        self.input_net_batch = self.input_shape[0]  # -1 for dynamic batch
        log_info('net input data size:', self.input_data_size)  # 不管是静态batch还是动态batch，都是网络总输入大小
        log_info('net input shape:', self.input_shape)  # net input shape:(1, 640, 640, 3)

    def get_output_info(self):
        self.output_dims = acl.mdl.get_output_dims(self.model_desc, 0)
        # shape = tuple(self.output_dims[0]["dims"])
        self.output_shape = tuple(self.output_dims[0]["dims"])  # (1, 25200, 85)
        self.output_data_size = self.output_data[0]["size"]
        self.net_batch = self.output_shape[0]  # 静态=batch，动态=最大batch，
        self.one_output_data_size = self.output_data_size // self.net_batch
        self.one_input_data_size = self.input_data_size // self.net_batch
        assert self.output_data_size == self.net_batch * self.one_output_data_size
        log_info('batch 1 output size:', self.one_output_data_size)
        log_info('net output shape:', self.output_shape)

    def gen_input_dataset(self, input_dev=None, input_size=0):
        if True:
            self.load_input_dataset = acl.mdl.create_dataset()
            input_num = acl.mdl.get_num_inputs(self.model_desc)
            # print('input num:', input_size)

            dynamicIdx, ret_dynamic = acl.mdl.get_input_index_by_name(self.model_desc, "ascend_mbatch_shape_data")
            for i in range(input_num):
                buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
                flag = ret_dynamic == ACL_SUCCESS and dynamicIdx == i
                if flag:  # dynamic
                    if self.isFirst_time:  # 第一次，正常为动态输入创建内存
                        # buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
                        buffer, ret = acl.rt.malloc(buffer_size, self.ACL_MEM_MALLOC_HUGE_ONLY)
                        check_ret("acl.rt.malloc", ret)
                        data = acl.create_data_buffer(buffer, buffer_size)
                        _, ret = acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
                        if ret:
                            acl.rt.free(buffer)
                            acl.destroy_data_buffer(data)
                            check_ret("acl.destroy_data_buffer", ret)

                        self.dynamic_buf[i] = {'buffer': buffer, 'size': buffer_size}  # 记录该动态内存信息，以后不再创建
                        self.input_data.append({"buffer": buffer, "size": buffer_size})
                    else:
                        data = acl.create_data_buffer(self.dynamic_buf[i]['buffer'],
                                                      self.dynamic_buf[i]['size'])  # 直接复用这块显存
                        acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
                else:
                    if self.input_isneed_malloc:
                        if self.isFirst_time:
                            # buffer_size = acl.mdl.get_input_size_by_index(self.model_desc, i)
                            buffer, ret = acl.rt.malloc(buffer_size, self.ACL_MEM_MALLOC_HUGE_ONLY)
                            data = acl.create_data_buffer(buffer, buffer_size)
                            _, ret = acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
                            self.dynamic_buf[i] = {'buffer': buffer, 'size': buffer_size}
                            self.input_data.append({"buffer": buffer, "size": buffer_size})
                        else:
                            data = acl.create_data_buffer(self.dynamic_buf[i]['buffer'],
                                                          self.dynamic_buf[i]['size'])  # 直接复用这块显存
                            acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
                    else:
                        if self.isFirst_time:
                            self.input_data.append({"buffer": None, "size": buffer_size})
                        else:
                            data = acl.create_data_buffer(input_dev, input_size)
                            acl.mdl.add_dataset_buffer(self.load_input_dataset, data)

                # print('input', i, 'size:', buffer_size)
            # print(self.dynamic_buf)
            # print(self.input_data)
            if self.isFirst_time:
                log_info('Gen input dataset success.')
            self.isFirst_time = False
        # else:
        #   self.load_input_dataset = acl.mdl.create_dataset()
        #  data = acl.create_data_buffer(input_dev, input_size)
        # acl.mdl.add_dataset_buffer(self.load_input_dataset, data)
        # log_info('Gen input dataset success.')

    def get_dynamic_batch_info(self):
        self.dynamicIdx, ret = acl.mdl.get_input_index_by_name(self.model_desc, "ascend_mbatch_shape_data")
        if ret != SUCCESS:
            log_error("get_input_index_by_name failed, ret = ", ret)
            self.dynamicIdx = -1
            return FAILED
        self.batch_dic, ret = acl.mdl.get_dynamic_batch(self.model_desc)
        if ret != SUCCESS:
            log_error("get_dynamic_batch failed, ret = ", ret)
            self.dynamicIdx = -1
            return FAILED
        log_info('[INFO] dynamicIdx = ', self.dynamicIdx)
        log_info("[INFO] get dynamic_batch = ", self.batch_dic)
        # {'batchCount': 10, 'batch': [1, 2, 4, 8, 16, 32, 64, 80, 96, 128]}
        self.batch_dic['batch'].sort()
        self.batch_list = self.batch_dic["batch"]
        return SUCCESS

    def set_dynamic_batch_size(self, batch):
        infer_batch, infer_input_size, ret = self.getDynamicInferInputSize(batch)
        ret = acl.mdl.set_dynamic_batch_size(self.model_id, self.load_input_dataset, self.dynamicIdx, infer_batch)
        if ret != SUCCESS:
            log_error("set_dynamic_batch_size failed, ret = ", ret)
            return FAILED
        return SUCCESS

    '''
    得到实际个batch的推理结果，不管哪种推理方式都可以使用该接口获取结果
    net_batch是网络的最大batch，模型转换时设置的最大batch，input_batch表示推理时实际的batch
    net_batch>=input_batch, net_batch>0 and input_batch>0
    '''

    def process_output_ex(self, input_batch=1):
        assert input_batch > 0 and self.net_batch >= input_batch
        shape = (input_batch,) + self.output_shape[1:]
        data_size = input_batch * self.one_output_data_size
        np_output = np.empty((data_size // 4,), dtype=np.float32)  # np_output 拉伸后的一维数据
        np_output_ptr, bytes_data = numpy_2_ptr(np_output)
        ret = acl.rt.memcpy(np_output_ptr, data_size, self.output_data[0]["buffer"], data_size,
                            ACL_MEMCPY_DEVICE_TO_HOST)
        check_ret("acl.rt.memcpy", ret)
        if "bytes_to_ptr" in dir(acl.util):
            np_output = np.frombuffer(bytes_data, dtype=np.float32)

        reshape_data = np_output.reshape(shape)  # 网络原输出形状的数据
        # log_info(np_output.shape, reshape_data.shape) #(2142000,)(1, 25200, 85)
        return [np_output], [reshape_data]

    # 获取网络最大batch个推理结果，当实际推理样本数刚好等于网络最大batch时，可以使用该接口
    def process_output(self):
        inference_data = []
        inference_result = []
        for i, item in enumerate(self.output_data):
            dims = acl.mdl.get_output_dims(self.model_desc, i)
            # shape = tuple(dims[i]["dims"])
            shape = tuple(dims[0]["dims"])  # (1, 25200, 85)
            data_size = self.output_data[i]["size"]

            # np_output = np.empty((data_size, ), dtype=np.byte)
            np_output = np.empty((data_size // 4,), dtype=np.float32)
            np_output_ptr, bytes_data = numpy_2_ptr(np_output)
            ret = acl.rt.memcpy(np_output_ptr, data_size, self.output_data[i]["buffer"], data_size,
                                ACL_MEMCPY_DEVICE_TO_HOST)
            check_ret("acl.rt.memcpy", ret)
            if "bytes_to_ptr" in dir(acl.util):
                np_output = np.frombuffer(bytes_data, dtype=np.float32)

            reshape_data = np_output.reshape(shape)
            # log_info(np_output.shape, reshape_data.shape) #(2142000,)(1, 25200, 85)
            inference_data.append(np_output)  # 拉伸后的一维数据
            inference_result.append(reshape_data)  # 网络原输出形状的数据

        return inference_data, inference_result

    # 载入单个样本的示例，实际中根据需要定义自己的数据处理并传输到模型输入device内存中
    def load_input_data(self, img):
        bytes_data = img.tobytes()
        # print('input bytes:', len(bytes_data))
        np_ptr = acl.util.bytes_to_ptr(bytes_data)
        # 将图片数据从Host传输到Device。
        acl.rt.memcpy(self.input_data[0]["buffer"], self.input_data[0]["size"], np_ptr,
                      self.input_data[0]["size"], self.ACL_MEMCPY_HOST_TO_DEVICE)

    # 动态推理时，得到合适的batchsize，因为有时候给定的batchsize不一定在batch列表中
    def getDynamicInferInputSize(self, batch):
        if self.dynamicIdx < 0:  # get_dynamic_batch_info failed
            return 0, 0, FAILED
        if batch not in self.batch_list:
            for i in range(len(self.batch_list)):
                if batch <= self.batch_list[i]:
                    break
            if i >= len(self.batch_list) - 1:
                if self.batch_list[-1] < batch:
                    log_error('inference batch {} > net max inference batch {}.'.format(batch, self.batch_list[-1]))
                    return 0, 0, FAILED
                else:
                    infer_batch = self.batch_list[-1]
            else:
                infer_batch = self.batch_list[i]
            log_warning('input batch {}, but inference batch {}'.format(batch, infer_batch))
        else:
            infer_batch = batch
        return infer_batch, infer_batch * self.one_input_data_size, SUCCESS

    # 静态推理接口,创建模型时设置input_isneed_malloc=True，结果按照实际推理时输入的样
    # 本数量去取即可
    def execute(self):
        ret = acl.mdl.execute(self.model_id, self.load_input_dataset, self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Execute model failed for acl.mdl.execute error, ret = ", ret)
            return FAILED
        return ACL_SUCCESS

    # input_size必须等于网络输入大小
    def execute_v2(self, input_dev, input_size):
        if input_size != self.input_data[0]['size']:
            log_error('input_size {} != {}'.format(input_size, self.input_data[0]['size']))
            return FAILED
        self.gen_input_dataset(input_dev, input_size)
        ret = acl.mdl.execute(self.model_id, self.load_input_dataset, self.load_output_dataset)
        if ret != ACL_SUCCESS:
            self.destroy_input_data()
            log_error("Execute model failed for acl.mdl.execute error, ret = ", ret)
            return FAILED
        self.destroy_input_data()
        return ACL_SUCCESS

    # 动态推理接口，输入数据在模型外部已经在device端就绪，创建模型时设置input_isneed_malloc=False
    # 注意：为了安全起见，建议input_dev大小应设置为网络最大batch个输入的大小。如果batchsize在动态
    # batch列表中，可以设置为batchsize个样本大小，否则设置为大于且最接近batchsize个样本大小的缓冲区
    # 使用该接口，强烈建议准备的batchsize在batch列表中，或input_dev按照batch最大值开辟
    def execute_dynamic_v2(self, input_dev, input_size, batchsize):
        if batchsize < 1 or batchsize > self.net_batch:
            log_error('batch must be in [0, {}], but input batch is {}'.format(self.net_batch, batchsize))
            return FAILED

        self.destroy_input_data()
        self.gen_input_dataset(input_dev, input_size)
        ret = self.set_dynamic_batch_size(batchsize)
        if ret != ACL_SUCCESS:
            log_error('set_dynamic_batch_size failed.')
            self.destroy_input_data()
            return FAILED
        ret = acl.mdl.execute(self.model_id, self.load_input_dataset, self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Execute model failed for acl.mdl.execute error, ret = ", ret)
            self.destroy_input_data()
            return FAILED
        return ACL_SUCCESS

    # 动态推理接口, 在推理前，数据要拷贝到输入数据集缓冲区中，创建模型时设置input_isneed_malloc=True
    # 动态推理，强烈建议使用该接口，安全；用户只需要准备不超过网络最大batch个输入，拷贝到模型输入buffer
    # 中即可
    def execute_dynamic_v1(self, batchsize=1):
        if batchsize < 1 or batchsize > self.net_batch:
            log_error('batch must be in [1, {}], but input batch is {}'.format(self.net_batch, batchsize))
            return FAILED
        ret = self.set_dynamic_batch_size(batchsize)
        if ret != ACL_SUCCESS:
            log_error('set_dynamic_batch_size failed.')
            return FAILED
        ret = acl.mdl.execute(self.model_id, self.load_input_dataset, self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Execute model failed for acl.mdl.execute error, ret = ", ret)
            return FAILED
        return ACL_SUCCESS

    def unload_model(self):
        if self.model_id:
            ret = acl.mdl.unload(self.model_id)
            if ret != ACL_SUCCESS:
                log_info("acl.mdl.unload error, ret = ", ret)
        if self.model_desc:
            ret = acl.mdl.destroy_desc(self.model_desc)
            if ret != ACL_SUCCESS:
                log_info("acl.mdl.destroy_desc error, ret = ", ret)
        log_info('unload model success.')

    def destroy_input_data(self):
        if self.load_input_dataset is None:
            return
        if True:
            input_num = acl.mdl.get_dataset_num_buffers(self.load_input_dataset)
            for i in range(input_num):
                data_buf = acl.mdl.get_dataset_buffer(self.load_input_dataset, i)
                if data_buf:
                    # data = acl.get_data_buffer_addr(data_buf)
                    # if data:
                    #   acl.rt.free(data)
                    ret = acl.destroy_data_buffer(data_buf)
                    if ret != ACL_SUCCESS:
                        log_error("Destroy data buffer error, ret = ", ret)

            ret = acl.mdl.destroy_dataset(self.load_input_dataset)
            if ret != ACL_SUCCESS:
                log_error("Destroy data buffer error, ret = ", ret)
            # log_info('Destroy input data success.')
            self.load_input_dataset = None
        else:
            if self.load_input_dataset:
                data_buf = acl.mdl.get_dataset_buffer(self.load_input_dataset, 0)
                if data_buf:
                    ret = acl.destroy_data_buffer(data_buf)
                ret = acl.mdl.destroy_dataset(self.load_input_dataset)
                self.load_input_dataset = None

    def destroy_output_data(self):
        if self.load_output_dataset is None:
            return
        output_num = acl.mdl.get_dataset_num_buffers(self.load_output_dataset)
        for i in range(output_num):
            data_buf = acl.mdl.get_dataset_buffer(self.load_output_dataset, i)
            if data_buf:
                # data = acl.get_data_buffer_addr(data_buf)
                # if data:
                #   acl.rt.free(data)
                ret = acl.destroy_data_buffer(data_buf)
                if ret != ACL_SUCCESS:
                    log_error("Destroy data buffer error, ret = ", ret)

        ret = acl.mdl.destroy_dataset(self.load_output_dataset)
        if ret != ACL_SUCCESS:
            log_error("Destroy data buffer error, ret = ", ret)
        log_info('Destroy output data success.')
        self.load_output_dataset = None

    def free_in_out_dev_buffer(self):
        if True:
            for i in range(len(self.input_data)):
                if self.input_data[i]['buffer']:
                    acl.rt.free(self.input_data[i]['buffer'])
                    self.input_data[i]['buffer'] = None
            self.input_data = []

            for i in range(len(self.output_data)):
                if self.output_data[i]['buffer']:
                    acl.rt.free(self.output_data[i]['buffer'])
                    self.output_data[i]['buffer'] = None
            self.output_data = []
        log_info('free input and output device memory success.')

    def destroy(self):
        if self.stream:
            ret = acl.rt.destroy_stream(self.stream)
            self.stream = None
        if self.context:
            acl.rt.destroy_context(self.context)
            self.context = None
        if self.is_init:
            acl.rt.reset_device(self.device_id)
            if self.acl_init:
                acl.finalize()
            log_info("Release acl resource success")
            self.is_init = False

    def __del__(self):
        self.unload_model()
        self.destroy_input_data()
        self.destroy_output_data()
        self.free_in_out_dev_buffer()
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
