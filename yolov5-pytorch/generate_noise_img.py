from PIL import Image
import numpy as np
import os

width, height = 640, 452

def block_random():
    block_size = 8  # 每个块的大小

    # 计算块的数量
    num_blocks_x = width // block_size
    num_blocks_y = height // block_size
    num_samples = 250
    root_path = './random_imgs'
    nw, nh = 3508, 2480 


    for i in range(num_samples):
        # 生成随机颜色块
        random_colors = np.random.randint(0, 256, (num_blocks_y, num_blocks_x, 3), dtype=np.uint8)

        # 创建全黑图片
        random_image = np.zeros((height, width, 3), dtype=np.uint8)

        # 填充颜色块
        for y in range(num_blocks_y):
            for x in range(num_blocks_x):
                color = random_colors[y, x]
                random_image[y*block_size:(y+1)*block_size, x*block_size:(x+1)*block_size] = color

        # 创建PIL图像
        random_image = Image.fromarray(random_image)
        random_image = random_image.resize((nw, nh), Image.BICUBIC)

        # 保存或显示图片
        random_image.save(os.path.join(root_path, f'random_image_{i}.png'))

block_random()
# random_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

# random_image = Image.fromarray(random_data)

# num_samples = 250
# root_path = './random_imgs'

# for i in range(num_samples):
#     random_image.save(os.path.join(root_path, f'random_image_{i}.png'))









# large block
# from PIL import Image
# import numpy as np

# # 设置图片大小和块大小
# width, height = 640, 640
# block_size = 40  # 每个块的大小

# # 计算块的数量
# num_blocks_x = width // block_size
# num_blocks_y = height // block_size

# # 生成随机颜色块
# random_colors = np.random.randint(0, 256, (num_blocks_y, num_blocks_x, 3), dtype=np.uint8)

# # 创建全黑图片
# random_image = np.zeros((height, width, 3), dtype=np.uint8)

# # 填充颜色块
# for y in range(num_blocks_y):
#     for x in range(num_blocks_x):
#         color = random_colors[y, x]
#         random_image[y*block_size:(y+1)*block_size, x*block_size:(x+1)*block_size] = color

# # 创建PIL图像
# random_image = Image.fromarray(random_image)

# # 保存或显示图片
# random_image.save('random_noise_image.png')
