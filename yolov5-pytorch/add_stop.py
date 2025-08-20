import cv2
import numpy as np

target_image = cv2.imread("./cascade_adv.jpg")  # 目标图片
red_text_image = cv2.imread("./big_stop.jpg")  # 红字图片

# 定义红字图片的四个顶点（源图像的坐标）
src_pts = np.float32([[0, 0], [red_text_image.shape[1], 0], 
                      [red_text_image.shape[1], red_text_image.shape[0]], [0, red_text_image.shape[0]]])

# 定义目标图片中的四个顶点（目标区域的坐标）
# dst_pts = np.float32([[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]])
dst_pts = np.float32([[199, 219], [443, 219], [550, 330.5], [83.5, 330.5]])

# 计算透视变换矩阵
M = cv2.getPerspectiveTransform(src_pts, dst_pts)

# 对红字图片进行透视变换
warped_image = cv2.warpPerspective(red_text_image, M, (target_image.shape[1], target_image.shape[0]))

# 提取红字部分（通过颜色掩码）
hsv = cv2.cvtColor(warped_image, cv2.COLOR_BGR2HSV)  # 转换到 HSV 色彩空间
lower_red = np.array([0, 120, 70])  # 红色的 HSV 范围 (可根据实际调整)
upper_red = np.array([10, 255, 255])
mask1 = cv2.inRange(hsv, lower_red, upper_red)

lower_red2 = np.array([170, 120, 70])  # 红色的另一部分范围
upper_red2 = np.array([180, 255, 255])
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

mask = mask1 + mask2  # 合并两个范围的掩码
mask_inv = cv2.bitwise_not(mask)  # 反向掩码，用于保留背景

# 分离红字部分
red_text = cv2.bitwise_and(warped_image, warped_image, mask=mask)
# 保留目标图片的背景
background = cv2.bitwise_and(target_image, target_image, mask=mask_inv)

# 将红字叠加到目标图片上
combined_image = cv2.add(background, red_text)


cv2.imwrite('stop_added_image.jpg', combined_image)