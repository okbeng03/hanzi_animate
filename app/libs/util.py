from collections import defaultdict
import numpy as np

def find_duplicates_and_positions(arr):
    value_indices = defaultdict(list)
    for idx, num in enumerate(arr):
        value_indices[num].append(idx)
    
    duplicates = {num: indices for num, indices in value_indices.items() if len(indices) > 1}
    return duplicates

def find_closest_point_manhattan(line_points, target_point):
    """寻找曼哈顿距离最接近的点"""
    min_diff = float('inf')
    closest_point = None
    
    for point in line_points:
        diff = abs(point[0] - target_point[0]) + abs(point[1] - target_point[1])  # 曼哈顿距离
        if diff < min_diff:
            min_diff = diff
            closest_point = point
    
    return closest_point

def align_path_by_map(p1, p2):
    """
    调整两条路径的方向使其一致（从左到右或从上到下）
    :param p1: 路径1，格式 [(y1, x1), (y2, x2), ...]
    :param p2: 路径2
    :return: 方向对齐后的 (p1, p2)
    """
    # 提取起点和终点（注意OpenCV的(y,x)格式）
    (y1_start, x1_start), (y1_end, x1_end) = p1[0], p1[-1]
    (y2_start, x2_start), (y2_end, x2_end) = p2[0], p2[-1]

    # 计算各方向的变化量
    dx1, dy1 = x1_end - x1_start, y1_end - y1_start
    dx2, dy2 = x2_end - x2_start, y2_end - y2_start

    # 选择变化更显著的方向（x或y）
    min_idx = np.argmin([abs(dy1), abs(dx1), abs(dy2), abs(dx2)])   

    # 比较该方向的变化量符号
    if min_idx % 2 == 0:
        # y 方向
        if dx1 * dx2 < 0:  # 符号相反
            p1.reverse()
    else:
        # x 方向
        if dy1 * dy2 < 0:  # 符号相反
            p1.reverse()

    return p1
