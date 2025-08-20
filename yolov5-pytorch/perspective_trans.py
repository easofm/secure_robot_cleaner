import cv2
import numpy as np

def ordinate_transform():
    pass


def crop_picture(image_path, save_path):
    image = cv2.imread(image_path)

    # 指定区域的坐标
    xmin, ymin, xmax, ymax = 128, 234, 400, 426

    # 提取区域
    cropped_image = image[ymin:ymax, xmin:xmax]

    # 保存提取的区域（可选）
    cv2.imwrite(save_path, cropped_image)

def ordinate_invert_transform(img_path='./adv_imgs/robot_cleaner/0.jpg', save_path='./adv_imgs/robot_cleaner/1.jpg'):
    img_dst = cv2.imread(img_path)
    print(img_dst.shape)

    # perspective transform
    # src = [[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]]
    # rectangle
    src = [233, 359], [391,359], [391,471], [233, 471]
    
    # src = [[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]]
    # src = ([[400,439], [780, 441], [1100, 662], [167, 662]])
    # table
    # src = [[935,1002], [3138, 1002], [3837,1600], [258,1600]]
    
    # dst = [[0, 0], [860, 0], [860, 500], [0, 500]]
    dst = [[0, 0], [990, 0], [990, 700], [0, 700]]
    # dst = [[0, 0], [4032, 0], [4032, 3024], [0, 3024]]

    src = np.float32(src)
    # rely on mark tool
    dst = np.float32(dst)

    M = cv2.getPerspectiveTransform(src, dst)
    warped_src = cv2.warpPerspective(img_dst, M, (990, 700))

    cv2.imwrite(save_path, warped_src)


def scale_box(box, size_src=[1280, 720], size_dst=[640, 640]):
    iw, ih  = size_src
    h, w    = size_dst
    #------------------------------#
    #   获得预测框
    #------------------------------#
    scale = min(w/iw, h/ih)
    nw = int(iw*scale)
    nh = int(ih*scale)
    dx = (w-nw)//2
    dy = (h-nh)//2
    #---------------------------------#
    #   对真实框进行调整
    #---------------------------------#
    if len(box)>0:
        box[:, 0] = box[:, 0]*nw/iw + dx
        box[:, 1] = box[:, 1]*nh/ih + dy
        # box[:, 0:2][box[:, ]<0] = 0
        # box[:, 2][box[:, 2]>w] = w
        # box[:, 3][box[:, 3]>h] = h
        # box_w = box[:, 2] - box[:, 0]
        # box_h = box[:, 3] - box[:, 1]
        # box = box[np.logical_and(box_w>1, box_h>1)] # discard invalid box

    return box

if __name__ == "__main__":
    input_shape = (1280, 720)
    img_src = cv2.imread("./big_stop.jpg")
    img_dst = cv2.imread("/home/lilzr/robot_cleaner_security/yolov5-pytorch/adv_imgs/robot_cleaner/3.jpg")
    h_src, w_src = img_src.shape[:2]
    # img_src = cv2.resize(img_src, (640, 640))
    # print(img.shape)
    src = np.float32([[0, 0], [w_src, 0], [w_src, h_src], [0, h_src]])
    # rely on mark tool
    
    
    # "./toilet_with_blue_mask_without_stop.jpg"
    # dst = np.float32([[435,510], [865,510], [1183,645], [142,645]])
    
    dst = np.float32([[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]])


    # # src pos integer to scaled pos integer
    # # box_scaled = scale_box(dst)
    # # print(box_scaled)
    # img_dst = cv2.resize(img_dst, input_shape)


    M = cv2.getPerspectiveTransform(src, dst)
    result = cv2.warpPerspective(img_src, M, (640, 640), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    warped_src = cv2.warpPerspective(img_src, M, (img_dst.shape[1], img_dst.shape[0]))

    mask = np.zeros_like(img_dst, dtype=np.uint8)
    black_background = np.zeros_like(img_dst, dtype=np.uint8)
    # # white_background = np.ones_like(img_src, dtype=np.uint8)
    # cv2.fillPoly(mask, [np.int32(dst)], (255, 255, 255))

    img_dst_mask = cv2.bitwise_and(img_dst, cv2.bitwise_not(mask))
    # img_dst_mask = cv2.bitwise_and(black_background, cv2.bitwise_not(mask))

    final_image = cv2.add(img_dst_mask, warped_src)

    cv2.imwrite('stop_to_add.jpg', final_image)
    # cv2.imwrite('stop_to_add.jpg', result)
    
    
    # warped image restoration
    # import os
    # PGD_dir = './adv_imgs_database/adv_imgs_gbgs/PGD'
    # invert_dir = './adv_imgs_database/adv_imgs_gbgs/PGD_invert'
    # file_names = os.listdir(PGD_dir)
    
    # for file_name in file_names:
    #     ord_path = os.path.join(PGD_dir, file_name)
    #     save_path = os.path.join(invert_dir, file_name)
    #     ordinate_invert_transform(ord_path, save_path)
    
    # ordinate_invert_transform()


    import os
    names = ['robot_cleaner', 'gbgs']
    name = names[0]
    # PGD_dir = f'./adv_imgs/{name}'
    delta = 1
    PGD_dir = f'./adv_imgs/ablation/rectangle/delta_{delta}/robot_cleaner'
    invert_dir = f'./adv_imgs_to_physics/ablation/rectangle/delta_{delta}/robot_cleaner'
    if not os.path.exists(invert_dir):
        os.makedirs(invert_dir)
        
    for name in range(10):
        img_path = os.path.join(PGD_dir, f"{name}.jpg")
        save_path = os.path.join(invert_dir, f"{name}.jpg")
        ordinate_invert_transform(img_path, save_path)
        
        # crop_picture(img_path, save_path)
    