import cv2
import matplotlib.pyplot as plt
import numpy as np
import cairosvg
import os

def robust_read(image_path):
    """
    鲁棒地读取图像
    """
    
    # 判断是否 svg
    ext = os.path.splitext(image_path)[1].lower()
    img = None
    
    if ext == ".svg":
        img = cairosvg.svg2png(url=image_path)
        img = np.frombuffer(img, np.uint8)
        img = cv2.imdecode(img, cv2.IMREAD_UNCHANGED)
    else:
        # 读取图像（保留原始值）
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    
    if len(img.shape) == 3:
        # 处理4通道（带透明度）图像
        if img.shape[2] == 4:
            alpha = img[:, :, 3] / 255.0
            rgb = img[:, :, :3].mean(axis=2)  # 转为灰度
            img = (rgb * alpha + 255 * (1 - alpha)).astype(np.uint8)
        # 处理3通道图像
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 已经是灰度图则直接使用
    else:
        img = img.copy()

    return img

def img_show(img, name):
    plt.imshow(img, cmap='gray')
    plt.title(name)
    plt.axis('off')
    plt.show()


def fade_threshold(img):
    """
    渐变阈值
    不是直接变成非黑即白
    而是黑色全部转成白色，非白色转成黑色带 alpha
    """
    
    result = np.zeros_like(img, np.uint8)
    
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            if img[i,j] == 0:
                result[i,j] = 255
            else:
                result[i,j] = 255 - img[i,j]
                
    return result

def ensure_clockwise(points):
    """判断非闭合路径的总体方向（CW or CCW）"""
    if len(points) < 3:
        return False
    
    cross_products = []
    for i in range(len(points) - 2):
        p0, p1, p2 = points[i], points[i+1], points[i+2]
        # OpenCV 坐标是 (y,x)，转换为 (x,y) 计算叉积
        v1 = (p0[1] - p1[1], p0[0] - p1[0])  # 注意交换 x,y
        v2 = (p2[1] - p1[1], p2[0] - p1[0])
        cross = v1[0] * v2[1] - v1[1] * v2[0]  # 叉积
        cross_products.append(cross)
    
    positive = sum(1 for c in cross_products if c > 0)
    negative = sum(1 for c in cross_products if c < 0)
    return points if negative > positive else points.reverse()  # 如果负叉积多，则是顺时针

# def ensure_clockwise(points):
#     """确保路径是顺时针方向，否则反转"""
#     if len(points) < 3:
#         return points
    
#     # 计算有向面积（叉积法）
#     x = np.array([p[0] for p in points])
#     y = np.array([p[1] for p in points])
#     signed_area = np.sum((x * np.roll(y, -1)) - (np.roll(x, -1) * y))
    
#     return points if signed_area < 0 else points[::-1]  # 面积负=顺时针

def is_large_arc(points, close_thresh=0.6):
    """
    判断路径是否是大于半圆的弧
    通过计算路径的起点和终点距离占总长度的比例很小
    """
    if len(points) < 3:
        return False
    
    points = np.array(points)

    dist_start_end = np.linalg.norm(points[0] - points[-1])
    perimeter = np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    
    is_closed = dist_start_end / perimeter < close_thresh    
    return is_closed
