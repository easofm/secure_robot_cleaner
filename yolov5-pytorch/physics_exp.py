import shutil
import os
import random
import cv2

import xml.etree.ElementTree as ET

def sample_and_copy(root_dir, dst_dir, num_samples=50):
    '''
    take samples and copy to VOC
    '''
    
    file_names = os.listdir(os.path.join(root_dir, 'JPEGImages'))
    total_num_files = len(file_names)
    sampled_indices = random.sample(range(total_num_files), num_samples)
    
    for index in sampled_indices:
        file_name = file_names[index][:-4]
        shutil.copy(os.path.join(root_dir, 'JPEGImages', file_name + '.jpg'), os.path.join(dst_dir, 'JPEGImages', file_name + '.jpg'))
        shutil.copy(os.path.join(root_dir, 'Annotations', file_name + '.xml'), os.path.join(dst_dir, 'Annotations', file_name + '.xml'))


def create_new_object():
    new_object = ET.Element("object")

    name = ET.SubElement(new_object, "name")
    name.text = "usbcable"
    # name.text = "usb"

    adv = ET.SubElement(new_object, "adv")
    adv.text = "1"

    pose = ET.SubElement(new_object, "pose")
    pose.text = "Unspecified"

    truncated = ET.SubElement(new_object, "truncated")
    truncated.text = "0"

    difficult = ET.SubElement(new_object, "difficult")
    difficult.text = "0"

    occluded = ET.SubElement(new_object, "occluded")
    occluded.text = "0"

    bndbox = ET.SubElement(new_object, "bndbox")
    
    # square
    # xmin = ET.SubElement(bndbox, "xmin")
    # xmin.text = "256"

    # ymin = ET.SubElement(bndbox, "ymin")
    # ymin.text = "189"

    # xmax = ET.SubElement(bndbox, "xmax")
    # xmax.text = "800"

    # ymax = ET.SubElement(bndbox, "ymax")
    # ymax.text = "573"
    # dst = np.float32([[400,439], [780, 441], [1100, 662], [167, 662]])
    
    # 
    xmin = ET.SubElement(bndbox, "xmin")
    xmin.text = "467"

    ymin = ET.SubElement(bndbox, "ymin")
    ymin.text = "439"

    xmax = ET.SubElement(bndbox, "xmax")
    xmax.text = "782"

    ymax = ET.SubElement(bndbox, "ymax")
    ymax.text = "662"

    return new_object


def modify_xml(xml_dir):
    file_names = os.listdir(os.path.join(xml_dir))
    
    for file_name in file_names:
        file_path = os.path.join(xml_dir, file_name)
        print(file_path)
        tree = ET.parse(file_path)
        root = tree.getroot()
        new_object = create_new_object()
        root.append(new_object)
        
        for obj in root.findall('object'):
            rtn = obj.findall('adv')
            if len(rtn) == 0:
                root.remove(obj)
        
        tree.write(file_path, encoding="utf-8")


def extract_frames():
    # 视频路径
    video_path = "./physics/video/robot_cleaner_2.mp4"  # 替换为你的视频文件路径
    output_dir = "./physics/extracted_frames"       # 保存帧的文件夹

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)

    # 检查视频是否成功打开
    if not cap.isOpened():
        print("无法打开视频，请检查路径！")
        exit()

    frame_count = 0

    # 循环读取视频帧
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 如果没有读取到帧，说明视频结束

        # 保存当前帧为图片
        frame_filename = os.path.join(output_dir, f"frame_{frame_count:04d}.jpg")
        cv2.imwrite(frame_filename, frame)
        print(f"保存帧: {frame_filename}")

        frame_count += 1

    # 释放视频对象
    cap.release()

    print(f"总共提取了 {frame_count} 帧，并保存到文件夹: {output_dir}")


if __name__ == "__main__":
    root_dir, dst_dir = './VOCdevkit_robot_cleaner/VOC2007/', './VOCdevkit/VOC2007/'
    # root_dir, dst_dir = './VOCdevkit_gbgs/VOC2007/', './VOCdevkit/VOC2007/'
    sample_and_copy(root_dir, dst_dir, num_samples=50)
    
    modify_xml(os.path.join(dst_dir + 'Annotations'))
    
    
    # extract_frames()