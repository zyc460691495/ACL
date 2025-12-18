import cv2
import os

# 打开视频文件
input_video_path = '329_right.mp4'
cap = cv2.VideoCapture(input_video_path)

# 获取视频的基本信息
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 创建保存图片的文件夹
output_folder = 'frames'
os.makedirs(output_folder, exist_ok=True)

# 逐帧读取视频并保存为图片
frame_count = 0
while True:
    ret, frame = cap.read()
    if frame_count > 10:
        break
    if not ret:
        break  # 如果没有更多的帧，退出循环

    # 构造保存图片的文件名
    frame_filename = os.path.join(output_folder, f'frame_{frame_count:04d}.jpg')

    # 保存当前帧为图片
    cv2.imwrite(frame_filename, frame)

    frame_count += 1

# 释放资源
cap.release()

print(f'{frame_count} frames saved to {output_folder}')
