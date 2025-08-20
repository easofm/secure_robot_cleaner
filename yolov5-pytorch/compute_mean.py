import numpy as np
from PIL import Image
import os

def calculate_mean_std(image_dir):
    # 初始化变量
    channel_sum = np.zeros(3)  # 假设 RGB 图片
    channel_squared_sum = np.zeros(3)
    num_pixels = 0

    # 遍历目录中的所有图片
    for filename in os.listdir(image_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            image_path = os.path.join(image_dir, filename)
            with Image.open(image_path) as img:
                img = img.convert('RGB')  # 确保是 RGB 格式
                img_array = np.array(img) / 255.0  # 归一化到 [0, 1]
                
                # 累加每个通道的总和和平方和
                channel_sum += img_array.sum(axis=(0, 1))
                channel_squared_sum += (img_array ** 2).sum(axis=(0, 1))
                num_pixels += img_array.shape[0] * img_array.shape[1]

    # 计算均值和方差
    mean = channel_sum / num_pixels
    variance = (channel_squared_sum / num_pixels) - (mean ** 2)
    std = np.sqrt(variance)

    return mean, std

# 使用示例
image_folder = './VOCdevkit_gbgs/VOC2007/JPEGImages'  # 替换为你的图片文件夹路径
mean, std = calculate_mean_std(image_folder)
