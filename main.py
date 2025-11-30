import cv2
import numpy as np

# --- 准备工作：创建一个测试图像 ---
# 创建一个 100x200 的蓝色图像 (BGR 格式)
img_bgr = np.zeros((100, 200, 3), dtype=np.uint8)
# img_bgr.shape 会是 (100, 200, 3) -> (高, 宽, 通道数)

# **核心概念：OpenCV 默认使用 BGR 格式**
# 图像的通道顺序是 蓝(B, 索引 0)、绿(G, 索引 1)、红(R, 索引 2)。
img_bgr[:, :, 0] = 255  # 将 Blue 通道设置为最大值 255 (纯蓝色)

cv2.imshow('1. Original BGR (Blue)', img_bgr) # 显示原图

# 关键函数讲解：cv2.cvtColor()
# 作用：将图像从一个颜色空间转换为另一个颜色空间。

# --- 1. 颜色空间转换 ---

# 转换为 RGB (在 Python 中，Matplotlib 和许多 Web 库更常用 RGB)
# cv2.COLOR_BGR2RGB：告诉函数将 BGR 转换为 RGB
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
cv2.imshow('2. Converted to RGB', img_rgb)
# 注意：在 cv2.imshow 中显示时，视觉上可能看不出区别，因为 cv2 窗口总是以 BGR 方式解析数据。

# 转换为灰度图 (许多 CV 算法如人脸检测、边缘检测都需要灰度输入，以减少计算量)
# 灰度图只有一个通道，形状会从 (H, W, 3) 变为 (H, W)
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
cv2.imshow('3. Converted to Gray', img_gray)


# 转换为 HSV (Hue, Saturation, Value - 用于基于颜色的识别或跟踪，因为它将颜色 (H) 与亮度 (V) 分离)
img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
cv2.imshow('4. Converted to HSV', img_hsv)


# 关键函数讲解：cv2.resize()
# 作用：调整图像的尺寸。

# --- 2. 几何变换：图像尺寸调整 ---
new_width = 400
new_height = 200

# (new_width, new_height) 是目标尺寸，注意顺序是 (宽, 高)
# interpolation=cv2.INTER_LINEAR：插值方法，用于填充新像素的值，线性插值是一种常用的方法。
img_resized = cv2.resize(img_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
cv2.imshow('5. Resized (2x Wide)', img_resized)

# 核心概念：图像裁剪（NumPy 切片）
# 图像在 NumPy 中是 (高, 宽, 通道) 的数组。裁剪通过切片实现：[起始高:结束高, 起始宽:结束宽]

# --- 3. 图像裁剪 ---
# 裁剪出图像的右下角四分之一区域 (原图 100x200)
# 高度从 50 到 100；宽度从 100 到 200
cropped_img = img_bgr[50:100, 100:200]
cv2.imshow('6. Cropped (Bottom Right)', cropped_img)


# 关键函数讲解：cv2.waitKey() 和 cv2.destroyAllWindows()
# cv2.waitKey(0)：等待用户按下任意键。在视频流中，我们会用 cv2.waitKey(1) 来等待 1 毫秒，实现循环播放。

print("图像转换和操作完成。")
cv2.waitKey(5000)
cv2.destroyAllWindows()
print("等待5秒结束，关闭窗口")