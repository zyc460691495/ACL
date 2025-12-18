ATC （Ascend Tensor Compiler）模型转换om格式

> https://www.hiascend.com/document/detail/zh/canncommercial/63RC1/inferapplicationdev/atctool/atctool_000005.html)

模型应用流程

<img src="C:\Users\46069\AppData\Roaming\Typora\typora-user-images\image-20231214093847157.png" alt="image-20231214093847157" style="zoom: 40%;" />

```c
#include "acl/acl.h"
#include <iostream>
#include <fstream>
#include <cstring>
#include <map>
using namespace std;

int main(){ 
 // 1.定义一个资源初始化的函数，用于AscendCL初始化、运行管理资源申请（指定计算设备）
 InitResource();
 /*
    int32_t deviceId = 0;
    void InitResource(){
        aclError ret = aclInit(nullptr); 初始化AscendCL
        ret = aclrtSetDevice(deviceId); 指定计算设备
    }
 */
 // 2.定义一个模型加载的函数，加载图片分类的模型，用于后续推理使用
 const char *modelPath = "../model/resnet50.om";
 LoadModel(modelPath);
 /*
    uint32_t modelId;
    void LoadModel(const char* modelPath){
        aclError ret = aclmdlLoadFromFile(modelPath, &modelId);
    }
 */
 // 3.定义一个读图片数据的函数，将测试图片数据读入内存，并传输到Device侧，用于后续推理使用
 const char *picturePath = "../data/dog1_1024_683.bin";
 LoadPicture(picturePath);    
 /*
    size_t pictureDataSize = 0;
    void *pictureHostData;
    void *pictureDeviceData;
    void ReadPictureTotHost(const char *picturePath){
         string fileName = picturePath;
         ifstream binFile(fileName, ifstream::binary);
         binFile.seekg(0, binFile.end);
         pictureDataSize = binFile.tellg();
         binFile.seekg(0, binFile.beg);
         aclError ret = aclrtMallocHost(&pictureHostData, pictureDataSize);
         binFile.read((char*)pictureHostData, pictureDataSize);
         binFile.close();
    }
    // 申请Device侧的内存，再以内存复制的方式将内存中的图片数据传输到Device
    void CopyDataFromHostToDevice(){
         aclError ret = aclrtMalloc(&pictureDeviceData, pictureDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
         ret = aclrtMemcpy(pictureDeviceData, pictureDataSize, pictureHostData, pictureDataSize, 
         ACL_MEMCPY_HOST_TO_DEVICE);
    }
    void LoadPicture(const char* picturePath){
         ReadPictureTotHost(picturePath);
         CopyDataFromHostToDevice();
    }
 */   
 // 4.定义一个推理的函数，用于执行推理
 Inference();
 // 5.定义一个推理结果数据处理的函数，用于在终端上屏显测试图片的top5置信度的类别编号
 PrintResult();
 // 6.定义一个模型卸载的函数，卸载图片分类的模型
 UnloadModel();
 /*
     void UnloadModel(){
         // 释放模型描述信息
         aclmdlDestroyDesc(modelDesc);
         // 卸载模型
         aclmdlUnload(modelId);
    }
 */
 // 7.定义一个函数，用于释放内存、销毁推理相关的数据类型，防止内存泄露
 UnloadPicture();
 /*
     void UnloadPicture(){
         aclError ret = aclrtFreeHost(pictureHostData);
         pictureHostData = nullptr;
         ret = aclrtFree(pictureDeviceData);
         pictureDeviceData = nullptr;
         aclDestoryDataBuffer(inputdataBuffer);
         inputdataBuffer = nullptr;
         aclmdlDestroyDataset(inputDataSet);
         inputDataSet = nullptr;

         ret = aclrtFreeHost(outputHostData);
         outputHostData = nullptr;
         ret = aclrtFree(outputDeviceData);
         outputDeviceData = nullptr;
         aclDestoryDataBuffer(outputdataBuffer);
         outputdataBuffer = nullptr;
         aclmdlDestroyDataset(outputDataSet);
         outputDataSet = nullptr;
    }
 */
 // 8.定义一个资源去初始化的函数，用于AscendCL去初始化、运行管理资源释放（释放计算设备）
 DestroyResource();
 /*
    void DestroyResource(){
         aclError ret = aclrtResetDevice(deviceId);
         aclFinalize();
    }
 */
}
```







模型推理数据类型

aclmdlDesc，模型加载成功后，用户可根据模型的ID，调用该数据类型下的操作接口获取该模型的描述信息，获取模型输入/输出的个数、内存大小、 维度信息、Format、数据类型等信息。

aclDataBuffer，描述每个输入/输出的内存地址、内存大小，获取内存地址、内存大小等，便于向内存中存放输入数据、获取输出数据。

aclmdlDataset，描述模型的输入/输出数据，模型可能存在多个输入、多个输出，调用aclmdlDataset类型的操作接口添加多个aclDataBuffer类型的数据。

<img src="C:\Users\46069\AppData\Roaming\Typora\typora-user-images\image-20231214100757850.png" alt="image-20231214100757850" style="zoom:50%;" />

模型推理流程

```c
aclmdlDataset *inputDataSet;
aclDataBuffer *inputDataBuffer;
aclmdlDataset *outputDataSet;
aclDataBuffer *outputDataBuffer
aclmdlDesc *modelDesc;
size_t outputDataSize = 0;
void *outputDeviceData;
// 准备模型推理的输入数据结构
void CreateModelInput(){
     // 创建aclmdlDataset类型的数据，描述模型推理的输入
     inputDataSet = aclmdlCreateDataset();
     inputDataBuffer = aclCreateDataBuffer(pictureDeviceData, pictureDataSize);
     aclError ret = aclmdlAddDataBuffer(inputDataSet, inputDataBuffer);
}
// 准备模型推理的输出数据结构
void CreateModelOutput(){
     // 创建模型描述信息
     modelDesc = aclmdlCreateDesc();
     aclError ret = aclmdlGetDesc(modelDesc, modelId);
     // 创建aclmdlDataset类型的数据，描述模型推理的输出
     outputDataSet = aclmdlCreateDataset();
     // 获取模型输出数据需占用的内存大小，单位为Byte
     outputDataSize = aclmdlGetOutputSizeByIndex(modelDesc, 0);
     // 申请输出内存
     ret = aclrtMalloc(&outputDeviceData, outputDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
     outDataBuffer = aclCreateDataBuffer(outputDeviceData, outputDataSize);
     ret = aclmdlAddDataBuffer(outputDataSet, outDataBuffer);
}
// 执行模型
void Inference(){
     CreateModelInput();
     CreateModelOutput();
     aclError ret = aclmdlExecute(modelId, inputDataSet, outputDataSet);
}
```

后处理

```c
void *outputHostData;
void PrintResult(){
 	 // 获取推理结果数据
     aclError ret = aclrtMallocHost(&outputHostData, outputDataSize);
     ret = aclrtMemcpy(outputHostData, outputDataSize, outputDeviceData, outputDataSize, 
     ACL_MEMCPY_DEVICE_TO_HOST);
     // 将内存中的数据转换为float类型
     float* outFloatData = reinterpret_cast<float*>(outputHostData);
     // 屏显测试图片的top5置信度的类别编号
     map<float,unsigned int,greater<float>> resultMap;
     for (unsigned int j = 0; j < outputDataSize / sizeof(float), ++j){
         resultMap[*outFloatData] = j;
         outFloatData++;
     }

     int cnt = 0;
     for (auto it = resultMap.begin();it != resultMap.end();++it){
         if(++cnt > 5){
             break;
         }
         printf("top %d: index[%d] value[%lf] \n", cnt, it->second, it->first);
     }
}
```

