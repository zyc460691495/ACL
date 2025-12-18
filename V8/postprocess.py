import cv2 as cv
from labels import label


class PostProcess(object):
    def __init__(self, modelWidth, modelHeight, classBuff, picture_file):
        # ---------------------yolo相关参数----------------------- # 
        self.modelHeight_ = modelHeight
        self.modelWidth_ = modelWidth
        self.classBuff = classBuff

        # confidence threshold
        self.confidenceThreshold = 0.25

        # class number
        # self.classNum = 10
        self.classNum = 80

        # number of (x, y, width, hight, confidence)
        self.offset = 5

        # total number = class number + (x, y, width, hight, confidence)
        self.totalNumber = self.classNum + self.offset

        # total number of boxs
        # (80*80 + 40*40 + 20*20) * 3
        self.modelOutputBoxNum = 25200

        # top 5 indexes correspond (x, y, width, hight, confidence),
        # and 5~85 indexes correspond object's confidence
        self.startIndex = 5

        self.yIndex = 1
        self.widthIndex = 2
        self.heightIndex = 3
        self.classConfidenceIndex = 4

        if isinstance(picture_file, str):
            self.srcImage = cv.imread(picture_file)  # 默认通道格式HWC
        else:
            self.srcImage = picture_file  # cvMat

        if self.srcImage is not None:
            self.srcWidth = self.srcImage.shape[1]
            self.srcHeight = self.srcImage.shape[0]
        else:
            print(f'load image {picture_file} failed!')
            self.srcWidth = 0
            self.srcHeight = 0

        self.NMSThreshold = 0.45

        # 长和宽中的最大值
        self.maxLength = self.modelWidth_ if self.modelWidth_ > self.modelHeight_ else self.modelHeight_

        # ------------------------画图相关参数-----------------------------#
        self.fountScale = 0.5
        self.lineSolid = 2
        self.labelOffset = 11
        self.fountColor = (0, 0, 255)
        self.colors = ((237, 149, 100), (0, 215, 255), (50, 205, 50), (139, 85, 26))
        self.half = 2

    def IOU(self, boxMax, boxCompare):
        xLeft = max(boxMax['x'], boxCompare['x'])
        yTop = max(boxMax['y'], boxCompare['y'])
        xRight = min(boxMax['x'] + boxMax['width'], boxCompare['x'] + boxCompare['width'])
        yBottom = min(boxMax['y'] + boxMax['height'], boxCompare['y'] + boxCompare['height'])
        width = max(0., xRight - xLeft)
        hight = max(0., yBottom - yTop)
        area = width * hight
        iou = area / (boxMax['width'] * boxMax['height'] + boxCompare['width'] * boxCompare['height'] - area)

        return iou

    def draw_one_box(self, i, one_box):
        leftUpPoint = {'x': 0, 'y': 0}
        rightBottomPoint = {'x': 0, 'y': 0}
        leftUpPoint['x'] = round(one_box['x'] - one_box['width'] / self.half)
        leftUpPoint['y'] = round(one_box['y'] - one_box['height'] / self.half)
        rightBottomPoint['x'] = round(one_box['x'] + one_box['width'] / self.half)
        rightBottomPoint['y'] = round(one_box['y'] + one_box['height'] / self.half)
        cv.rectangle(self.srcImage, (leftUpPoint['x'], leftUpPoint['y']),
                     (rightBottomPoint['x'], rightBottomPoint['y']), \
                     self.colors[i % len(self.colors)], self.lineSolid)
        className = label[one_box['classIndex']]
        markString = str(one_box['score']) + ":" + className
        cv.putText(self.srcImage, markString, (leftUpPoint['x'], leftUpPoint['y'] + self.labelOffset),
                   cv.FONT_HERSHEY_COMPLEX, self.fountScale, self.fountColor)

    def drawAllBox(self):
        if self.srcImage is None:
            for b in self.result:
                print('(', b['x'], b['y'], b['width'], b['height'], ')', b['score'], b['classIndex'])  # , b['index'])
            return

        for i in range(len(self.result)):
            self.draw_one_box(i, self.result[i])

    def nms(self):

        pass

    def getAllBox(self, ):
        self.boxes = []

        for i in range(0, self.modelOutputBoxNum):
            self.maxValue = 0.
            self.maxIndex = 0.

            for j in range(self.startIndex, self.totalNumber):
                value = self.classBuff[i * self.totalNumber + j] * self.classBuff[
                    i * self.totalNumber + self.classConfidenceIndex]
                if (value > self.maxValue):
                    # index of class
                    self.maxIndex = j - self.startIndex
                    self.maxValue = value

            classConfidence = self.classBuff[i * self.totalNumber + self.classConfidenceIndex]
            if classConfidence >= self.confidenceThreshold:
                # index of object's confidence
                index = i * self.totalNumber + self.maxIndex + self.startIndex

                # finalConfidence = class confidence * object's confidence
                finalConfidence = classConfidence * self.classBuff[index]
                box = {}
                box["x"] = self.classBuff[i * self.totalNumber] * self.srcWidth / self.modelWidth_
                box['y'] = self.classBuff[i * self.totalNumber + self.yIndex] * self.srcHeight / self.modelHeight_
                box['width'] = self.classBuff[i * self.totalNumber + self.widthIndex] * self.srcWidth / self.modelWidth_
                box['height'] = self.classBuff[
                                    i * self.totalNumber + self.heightIndex] * self.srcHeight / self.modelHeight_
                box['score'] = finalConfidence
                box['classIndex'] = self.maxIndex
                box['index'] = i
                if (self.maxIndex < self.classNum):
                    self.boxes.append(box)

    def getFinalBox(self):
        self.result = []

        # 对boxes安装置信度从高到底排序
        self.boxes.sort(key=lambda x: x['score'])
        self.boxes = self.boxes[::-1]
        # for b in self.boxes:
        #   print(b['x'], b['y'], b['width'], b['height'], b['score'], b['classIndex'], b['index'])

        #
        # input("Please press【Enter】key to continue......")
        # nms
        boxMax = {}
        boxCompare = {}
        # print(len(self.boxes))
        while len(self.boxes) > 0:
            index = 1
            self.result.append(self.boxes[0])
            while len(self.boxes) > index:
                boxMax['score'] = self.boxes[0]['score']
                boxMax['classIndex'] = self.boxes[0]['classIndex']
                boxMax['index'] = self.boxes[0]['index']

                # translate point by maxLength * boxes[0].classIndex to
                # avoid bumping into two boxes of different classes
                boxMax['x'] = self.boxes[0]['x'] + self.maxLength * self.boxes[0]['classIndex']
                boxMax['y'] = self.boxes[0]['y'] + self.maxLength * self.boxes[0]['classIndex']
                boxMax['width'] = self.boxes[0]['width']
                boxMax['height'] = self.boxes[0]['height']

                boxCompare['score'] = self.boxes[index]['score']
                boxCompare['classIndex'] = self.boxes[index]['classIndex']
                boxCompare['index'] = self.boxes[index]['index']

                # translate point by maxLength * boxes[0].classIndex to
                # avoid bumping into two boxes of different classes
                boxCompare['x'] = self.boxes[index]['x'] + self.boxes[index]['classIndex'] * self.maxLength
                boxCompare['y'] = self.boxes[index]['y'] + self.boxes[index]['classIndex'] * self.maxLength
                boxCompare['width'] = self.boxes[index]['width']
                boxCompare['height'] = self.boxes[index]['height']

                # the overlapping part of the two boxes
                '''
                xLeft = max(boxMax['x'], boxCompare['x'])
                yTop = max(boxMax['y'], boxCompare['y'])
                xRight = min(boxMax['x'] + boxMax['width'], boxCompare['x'] + boxCompare['width'])
                yBottom = min(boxMax['y'] + boxMax['height'], boxCompare['y'] + boxCompare['height'])
                width = max(0., xRight - xLeft)
                hight = max(0., yBottom - yTop)
                area = width * hight
                iou =  area / (boxMax['width'] * boxMax['height'] + boxCompare['width'] * boxCompare['height'] - area)
                '''
                iou = self.IOU(boxMax, boxCompare)

                # filter boxes by NMS threshold
                if iou > self.NMSThreshold:
                    # self.boxes.erase(self.boxes.begin() + index)
                    del self.boxes[index]
                    continue
                index += 1

            # self.boxes.erase(self.boxes.begin())
            del self.boxes[0]

    def save_visImage(self, result_image_file_path):
        if self.srcImage is not None:
            cv.imwrite(result_image_file_path, self.srcImage)
