模型转换（ATC）命令

模型转换按batch分为动态batch和静态batch，按模型输入分为RGB和YUV。故一般有四种情况，下面都是将onnx格式转为om格式

- 静态batch+RGB

  ```sh
  atc --model=model_path --framework=5 --output=yolov7x_rgb_640_64 --input_shape="images:64,3,640,640" --soc_version=Ascend310P3
  # 这里的64控制静态batch的大小，640代表模型的输入大小
  ```

- 动态batch+RGB

  ```sh
  atc --model=model_path --framework=5 --output=yolov7x_rgb_640_1_2_4_8_16_32_64 --input_shape="images:-1,3,640,640" --dynamic_batch_size="1,2,4,8,16,32,64" --soc_version=Ascend310P3
  # 将batch设置为-1代表动态batch，dynamic_batch_size为动态batch档位，即模型的输入bacth大小只能是其中之一
  ```

- 静态batch+YUV

  ```sh
  atc --model=model_path --framework=5 --output=yolov7x_yuv_640_64 --input_shape="images:64,3,640,640" --soc_version=Ascend310P3 --insert_op_conf=aipp.cfg
  # 加上insert_op_conf，模型的输入为yuv格式
  ```

- 动态batch+YUV

  ```sh
  atc --model=modelpath --framework=5 --output=yolov7x_yuv_640_1_2_4_8 --input_shape="images:-1,3,640,640" --dynamic_batch_size="1,2,4,8" --soc_version=Ascend310P3 --insert_op_conf=aipp.cfg
  ```





查看硬件信息

- host端

  ```sh
  watch -n 1 free -m
  ```

- device端

  ```sh
  watch -n 1 npu-smi info
  ```

  

- 

1. 服务器pytorch cpu跑，可视化注释掉，保存可视化图片
2. pt模型转静态模型 动态模型。静态batch，比如1， 2， 4， 8， 16， 32， 64等，动态，档位自己设置；每种有rgb输入的模型和dvpp输入的模型。
3. 2中的，读取视频就用rgb模型，静态和动态；可视化图片保存。
4. 2中的视频先转为图片，然后读取图片，dvpp静态和动态分别处理看看。
注意：
1. 每组实验跑的过程中观察cpu npu显存变化情况，主要看是否有泄露，可以把cpu npu实时重定向到文件中，然后观察文件，或读取可视化出来。
2. 服务器没有GUI，可视化不起作用，保存结果图片。
3. 观察一下rgb dvpp 原生pytorch检测结果的差异。
4. 不管静态batch还是动态batch，如果batch>1，那么你用那套代码，有些逻辑你要修改；
5. 模型转换后，使用om推理时，使用自己封装的类加载om，数据预处理，可视化使用他们的，结果结果有一个接口输出的与pytorch一样。













```
{'box_nums': 6, 'raw_img': array(), 'boxes': array([[       1167,         574,        1437,         756],
       [        165,         530,         344,         677],
       [        225,         557,         344,         676],
       [       1760,         781,        1792,         860],
       [        618,         925,         656,        1036],
       [        279,         697,         304,         719]], dtype=float32), 'scores': array([    0.98422,     0.98194,     0.97463,     0.95052,      0.9325,     0.91052], dtype=float32), 'class_ids': array([          3,           0,           1,          10,          10,          12], dtype=float32)}
```

