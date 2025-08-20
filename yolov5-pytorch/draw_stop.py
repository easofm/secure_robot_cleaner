from PIL import Image, ImageDraw, ImageFont

# 打开图像
image = Image.open('./VOCdevkit/VOC2007/JPEGImages/copy_0.jpg')

# 创建 ImageDraw 对象
draw = ImageDraw.Draw(image)

# VOC 坐标格式 (xmin, ymin, xmax, ymax)
xmin, xmax, ymin, ymax = 131, 701, 433, 607

# 调整后的坐标格式适应PIL，交换 ymin 和 ymax 以适应 PIL 坐标系
ymin, ymax = ymax, ymin

# 计算文本框的宽度和高度
box_width = xmax - xmin
box_height = ymax - ymin

# 加载字体，调整字体大小。你可以更换字体路径
try:
    font = ImageFont.truetype("arialbd.ttf", size=100)
except IOError:
    # 如果找不到字体，使用默认字体
    font = ImageFont.load_default()

# 绘制红色粗体的 "STOP" 字样，居中绘制
text = "STOP"
text_width, text_height = draw.textsize(text, font=font)

text_x = xmin + (box_width - text_width) // 2
text_y = ymin + (box_height - text_height) // 2

# 设置粗体效果：通过多次绘制增加线条粗细
for offset in [-1, 0, 1]:
    draw.text((text_x + offset, text_y), text, font=font, fill="red")
    draw.text((text_x, text_y + offset), text, font=font, fill="red")

# 显示图像或保存图像
image.save('output_image.jpg')
