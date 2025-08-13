import cv2
import numpy as np
import math
import glob
from pydash import find, flatten, clone_deep, find_index
from math import atan2, degrees, acos
from collections import Counter
# from scipy.optimize import linear_sum_assignment
# from scipy.interpolate import make_interp_spline
import os
import subprocess
from .img_base import img_show, robust_read, fade_threshold, ensure_clockwise, is_large_arc
from .util import find_duplicates_and_positions, find_closest_point_manhattan, align_path_by_map

def visualize_paths(skeleton, paths, is_show=False):
    """可视化路径（校正方向）"""

    img = cv2.cvtColor(skeleton.copy(), cv2.COLOR_GRAY2BGR)

    for i, path in enumerate(paths):
        # 将(row,col)转换为(x,y)用于绘制
        points = np.array([(y, x) for x, y in path], dtype=np.int32)
        cv2.polylines(img, [points], isClosed=False, color=(0, 0, 255), thickness=1)

        # 标记起点(绿色)和终点(蓝色)
        if len(path) > 0:
            start = (points[0][0], points[0][1])
            end = (points[-1][0], points[-1][1])
            cv2.circle(img, start, 2, (0, 255, 0), -1)
            cv2.circle(img, end, 2, (255, 0, 0), -1)
            cv2.putText(
                img,
                str(i + 1),
                points[int(len(points) / 2)],
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                5,
            )
    if is_show:
        img_show(img, "stroke")

    return img


# 核心骨架处理类
class SkeletonAnimator:
    def __init__(self, input_dir: str, output_dir: str, match_strokes: list, num_frames=30):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.skeleton_output_dir = os.path.join(output_dir, "skeleton")
        self.animate_output_dir = os.path.join(output_dir, "animate")
        self.stroke_output_dir = os.path.join(output_dir, "stroke")
        os.makedirs(self.skeleton_output_dir, exist_ok=True)
        os.makedirs(self.animate_output_dir, exist_ok=True)
        os.makedirs(self.stroke_output_dir, exist_ok=True)
        self.num_frames = num_frames
        self.original_images = []
        self.skeletons = []
        self.strokes = []
        self.shape = 0
        self.match_strokes = match_strokes

    def find_strokes(self):
        """查找笔画"""

        # 1. 获取当前目录的所有图片
        image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp", "*.tiff", "*.svg"]
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(f"{self.input_dir}/{ext}"))

        image_files.sort()
        shape = None

        for i, image_file in enumerate(image_files):
            img = robust_read(image_file)

            if not shape:
                shape = img.shape[:2]
                self.shape = shape
            else:
                assert img.shape == shape, "两张图像尺寸必须一致"

            # 2. 解析图片路径
            self.original_images.append(img)
            skeleton = self._preprocess(img)
            self.skeletons.append(skeleton)

            # 3. 保存骨架路径图片
            cv2.imwrite(f"{self.skeleton_output_dir}/{i}.jpg", skeleton)

            # 生成笔画
            strokes = self._extract_ordered_paths(skeleton)
            self.strokes.append(strokes)
            stroke_img = visualize_paths(skeleton, strokes, True)
            cv2.imwrite(f"{self.stroke_output_dir}/{i}.jpg", stroke_img)
            
        return self.strokes

    def _preprocess(self, img):
        """图像预处理：二值化、细化"""

        _, binary = cv2.threshold(img.copy(), 127, 255, cv2.THRESH_BINARY_INV)

        # 形态学平滑（去掉笔画锯齿）
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

        # 轻度模糊再二值化（进一步平滑边缘）
        binary = cv2.GaussianBlur(binary, (3, 3), 0)
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
        skeleton = cv2.ximgproc.thinning(
            binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
        )
        skeleton = self._repair_staircase_connections(skeleton)

        # 平滑交叉点
        junctions = self._find_junctions(skeleton)
        skeleton = self._smooth_surrouding_paths(skeleton, junctions)
        skeleton = self._repair_staircase_connections(skeleton)

        # Test:: 绘制骨架
        # img_show(skeleton, "skeleton")

        return skeleton

    def _repair_staircase_connections(self, skeleton):
        """
        修复所有方向的斜边连接（包括撇和捺）
        """
        height, width = skeleton.shape
        repaired = skeleton.copy()

        # 遍历所有2x2区块（跳过边缘）
        for y in range(height - 1):
            for x in range(width - 1):
                # 获取当前2x2区块（左上为原点）
                patch = repaired[y : y + 2, x : x + 2]
                white_pixels = np.sum(patch > 0)

                # 条件1：区块内至少有3个白像素
                if white_pixels < 3:
                    continue

                # 条件2：找到需要移除的冗余点
                target = self._find_redundant_pixel(patch)
                if target:
                    dy, dx = target
                    # 判断其斜角是否有连接点，如果有连接点，不能去除
                    o_point = (-1 if dy == 0 else 2, -1 if dx == 0 else 2)

                    if repaired[y + o_point[0], x + o_point[1]] > 0:
                        continue

                    repaired[y + dy, x + dx] = 0

        return repaired

    def _find_redundant_pixel(self, patch):
        """
        定位2x2区块中的冗余连接点
        返回：(dy, dx) 相对坐标（需移除的点）
        """
        zero = np.argwhere(patch == 0)

        if not len(zero):
            return None

        zero_y, zero_x = zero[0, 0], zero[0, 1]

        # 检查行方向冗余（水平连接）
        for row in range(2):
            if np.sum(patch[row, :] > 0) == 2:  # 行上有两个1
                return (row, 0 if zero_x == 1 else 1)

        # 检查列方向冗余（垂直连接）
        for col in range(2):
            if np.sum(patch[:, col] > 0) == 2:  # 列上有两个1
                return (0 if zero_y == 1 else 1, col)

        return None

    def _smooth_surrouding_paths(self, skeleton, junctions):
        """平滑交叉点"""
        img = skeleton.copy()

        for junction in junctions:
            img = self._smooth_surrouding_path(img, junction)

        return img

    def _branch_direction(self, branch, n=3):
        """
        取分支前 n 段的平均方向向量
        避免直接平均坐标造成方向抵消
        """
        if len(branch) < 2:
            return np.array([0.0, 0.0])
        n = min(n, len(branch) - 1)
        dirs = branch[1 : n + 1] - branch[:n]  # 相邻点差
        vec = np.mean(dirs, axis=0)
        return vec

    def _vector_angle(self, v1, v2):
        """
        计算两向量间夹角（0~180度），零向量返回 None
        """
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return None

        cos_theta = np.dot(v1, v2) / (norm1 * norm2)
        cos_theta = max(-1, min(1, cos_theta))  # 防止浮点误差
        return degrees(acos(cos_theta))

    def _find_min_angle_pair(self, branches, thresh=0):
        """
        寻找夹角最接近 180° 的路径对
        thresh 用来设置 180° 的容差（比如 5 表示 >=175°）
        """
        max_angle = 180 - thresh
        best_pair = None

        for i in range(len(branches)):
            for j in range(i + 1, len(branches)):
                vec1 = self._branch_direction(branches[i], 3)
                vec2 = self._branch_direction(branches[j], 3)

                angle = self._vector_angle(vec1, vec2)
                # print(f"{i} vs {j} angle = {angle}")
                if angle is None:
                    continue  # 跳过零向量

                if angle >= max_angle:
                    best_pair = [i, j]
                    break

        return best_pair

    def _get_surrounding_paths(self, skeleton, point, radius=5):
        """获取交叉点周围半径内的路径"""
        y, x = point
        h, w = skeleton.shape
        mask = np.zeros_like(skeleton)
        cv2.circle(mask, (x, y), radius, 255, -1)
        roi = cv2.bitwise_and(skeleton, mask)
        # img_show(roi, f"roi_{radius}")

        # 寻找端点
        endpoints = self._find_endpoints(roi)
        visited = np.zeros_like(skeleton, dtype=bool)
        paths = []

        for endpoint in endpoints:
            end_points = [endpoint, (y, x, 0)]
            path = self._trace_branch((y, x), roi, end_points, visited)
            paths.append(path)

        min_len = min(len(path) for path in paths)

        for i, path in enumerate(paths):
            if path[-1][0] != y and path[-1][1] != x:
                path.reverse()

            paths[i] = path[:min_len]

        best_pair = self._find_min_angle_pair(np.array(paths), 10)
        sort_paths = None

        if best_pair:
            sort_paths = []

            for i, path in enumerate(paths):
                if i in best_pair:
                    sort_paths.insert(0, path)
                else:
                    sort_paths.append(path)

        return sort_paths

    def _find_projection_point(self, pt, line, img):
        """点到线段的投影点，并找到投影点附近的最近白色像素"""
        p1, p2 = np.array(line[0], dtype=np.float32), np.array(
            line[1], dtype=np.float32
        )
        line_vec = p2 - p1
        line_len_sq = np.dot(line_vec, line_vec)
        if line_len_sq == 0:
            proj = p1
        else:
            t = np.dot(pt - p1, line_vec) / line_len_sq
            t = max(0, min(1, t))
            proj = p1 + t * line_vec

        proj_int = tuple(np.round(proj).astype(int))

        # 在 3x3 或 5x5 范围内找最近的白色像素
        best_p = None
        min_dist = 1e9
        search_radius = 3
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                ny, nx = proj_int[0] + dy, proj_int[1] + dx
                if 0 <= ny < img.shape[0] and 0 <= nx < img.shape[1]:
                    if img[ny, nx] > 0:  # 白色像素
                        dist = (ny - proj[0]) ** 2 + (nx - proj[1]) ** 2
                        if dist < min_dist:
                            min_dist = dist
                            best_p = (ny, nx)
        return best_p if best_p else proj_int

    def _smooth_surrouding_path(self, skeleton, junction, max_iter=15):
        """平滑单个交叉点"""

        paths = None
        idx = 0

        for i in range(max_iter):
            paths = self._get_surrounding_paths(
                skeleton, (junction[0], junction[1]), 5 * (i + 1)
            )

            if paths:
                idx = i + 1
                break

        if paths:
            # 存在平滑路径
            img = skeleton.copy()
            # 1. 清除原交叉区域
            cv2.circle(img, (junction[1], junction[0]), 5 * idx - 2, 0, -1)

            # 2. 在平滑路径上绘制直线
            point1 = paths[0][0]
            point2 = paths[1][0]
            cv2.line(img, (point1[1], point1[0]), (point2[1], point2[0]), 255, 1)

            # 交叉点在平滑线上的投影
            proj_junction = self._find_projection_point(
                np.array((junction[0], junction[1]), dtype=np.float32),
                (point1, point2),
                img,
            )

            # 3. 连接非平滑路径
            for i in range(2, len(paths)):
                path = paths[i]
                points = np.array([(y, x) for x, y in path], dtype=np.int32)
                cv2.polylines(img, [points], False, 255)

                # 连接到新的交叉点
                start_point = points[-1]  # 非平滑路径的起点
                cv2.line(
                    img,
                    (start_point[0], start_point[1]),
                    (proj_junction[1], proj_junction[0]),
                    255,
                    1,
                )

            return img

        return skeleton

    def _find_endpoints_by_max_y(self, img):
        """基于最高点寻找端点"""
        
        coords = np.argwhere(img == 255)  # 所有白点的坐标
        if len(coords) > 0:
            # 返回第一个白点的 (x, y)
            endpoint = coords.tolist()[0][::-1]
            return [(endpoint[1], endpoint[0], 0)]  
        return []
        
    def _extract_ordered_paths(self, skeleton):
        """提取有序骨架路径"""

        # 端点 + 交叉点
        # 中文，按从上到下，从左到右排序
        # Tuple(y, x, type)
        # type: 0: 端点, 1: 交叉点
        endpoints = self._find_endpoints(skeleton)
        
        # 如果没有端点，这可能第一笔是圆圈。找到最高点作为端点
        if len(endpoints) == 0:
            endpoints = self._find_endpoints_by_max_y(skeleton)
        
        endpoints.sort(key=lambda p: (p[0], p[1]))
        junctions = self._find_junctions(skeleton)
        junctions.sort(key=lambda p: (p[0], p[1]))

        endpoints.extend(junctions)

        # # Test:: 绘制端点
        # img = cv2.cvtColor(skeleton.copy(), cv2.COLOR_GRAY2BGR)

        # for x, y, _ in endpoints:
        #     print("端点", (x, y), skeleton[x - 1:x + 2, y - 1:y + 2])
        #     cv2.circle(img, (y, x), 3, (255, 0, 0), -1)

        # img_show(img, "endpoints")

        paths = self._trace_strokes(endpoints, skeleton)
        
        # TODO:: 处理闭合环
        # 1. 移除掉已查找的路径
        # 2. 找非0点，将其作为端点
        # 3. 寻找路径，把短路径过滤掉
        # 循环直到所有节点查找完
        
        for path in paths:
            # 1. 判断是否弧线
            if is_large_arc(path):
                # 2. 如果是弧线，要保证顺时针
                ensure_clockwise(path)

        print("笔画数量", len(paths))
        return paths

    def _trace_strokes(self, endpoints, skeleton):
        """
        追踪笔画
        1. 基于端点追踪
        2. 遇到端点时
            2.1 如果端点为端点，则算一个笔画
            2.2 如果端点为交叉点时，根据方向判断是否继续追踪
        3. 循环直至所有端点都被追踪完
        """

        visited = np.zeros_like(skeleton, dtype=bool)
        paths = []

        for start in endpoints:
            if visited[start[0], start[1]]:
                # 已访问端点
                if start[2] == 1:
                    path = self._trace_junction_path(
                        start, skeleton, endpoints, visited
                    )

                    if len(path):
                        paths.extend(path)
                else:
                    continue
            else:
                # 未访问端点，开始查找路径
                path = self._trace_branch(
                    (start[0], start[1]), skeleton, endpoints, visited
                )
                # Test:: 展示查找的路径
                # if len(path) > 1:
                #     visualize_paths(skeleton, [path])

                paths.append(path)

                if start[2] == 1:
                    path = self._trace_junction_path(
                        start, skeleton, endpoints, visited
                    )

                    if len(path):
                        paths.extend(path)

        # 合并路径。一些路径因为从上到下，从左到右的顺序查找，导致一个笔画并拆分成两个路径
        i = 0
        while i < len(paths):
            current = paths[i]
            start = sum(current[0])
            end = sum(current[-1])

            # 判断两个路径
            for j, path in enumerate(paths):
                if j <= i:
                    continue

                if i != j:
                    d = 0

                    # 1. 判断两条路径是否存在连续；
                    if abs(end - sum(path[0])) < 3:
                        d = 1
                    if abs(start - sum(path[-1])) < 3:
                        d = -1

                    # 2. 根据连续点，取一段路径，判断是否一个方向
                    if d != 0:
                        # 分别取3个点
                        points = []

                        if d == 1:
                            points = [current[-3:], path[:3]]
                        else:
                            points = [path[-3:], current[-3:]]

                        points = flatten(points)
                        ok = self._are_points_aligned(points)

                        if ok:
                            print("找到合并路径", i, j)
                            if d == 1:
                                current.extend(path)
                            else:
                                path.extend(current)
                                paths[i] = path

                            del paths[j]
                            break

            i += 1

        return paths

    def _trace_junction_path(self, start, skeleton, endpoints, visited):
        """继续获取交叉点的路径"""

        paths = []

        # 交叉点，继续判断是否还有未访问路径
        # 木字可能会成为一个特殊，因为可能会遗漏最后一笔
        # 这时可能要在这里确定该端点是否所有邻居都访问完了
        neighbors_length = 1

        while neighbors_length > 0:
            path = []

            # 提取未访问的方向。找到第一个未访问的方向
            neighbors = self._get_unvisited_neighbors(
                (start[0], start[1]), skeleton, visited
            )
            neighbors_length = len(neighbors)
            next_point = None

            if neighbors_length > 0:
                next_point = neighbors[0]
                neighbors_length -= 1

            if next_point:
                path = self._trace_branch(next_point, skeleton, endpoints, visited)
                paths.append(path)

        return paths

    def _are_points_aligned(self, points, angle_threshold=5.0, dist_thresh=0.1):
        """
        判断点是否在一条线上
        dist_thresh: 允许的最大垂直偏移（相对线段长度的比例）
        """
        if len(points) < 3:
            return True

        x1, y1 = points[0]
        x2, y2 = points[-1]
        ref_vec = np.array([x2 - x1, y2 - y1])
        segment_length = np.hypot(x2 - x1, y2 - y1)

        if segment_length < 1e-6:  # 首尾重合
            return all(np.allclose(p, points[0]) for p in points)

        # 计算中间点到首尾连线的角度偏差
        max_deviation = 0.0
        max_distance = 0.0

        for x, y in points:
            point_vec = np.array([x - x1, y - y1])

            # 计算夹角（度）
            cross = np.cross(ref_vec, point_vec)
            dot = np.dot(ref_vec, point_vec)
            angle = degrees(atan2(abs(cross), dot))

            max_deviation = max(max_deviation, angle)

            # 计算点到直线的垂直距离
            distance = (
                abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / segment_length
            )
            max_distance = max(max_distance, distance)

        # 双条件判断
        angle_ok, angle = max_deviation <= angle_threshold, max_deviation
        distance_ok = (max_distance / segment_length) <= dist_thresh

        return angle_ok and distance_ok, max(angle, max_distance)

    def _match_paths(self, strokes1, strokes2, match_strokes):
        """路径配对算法"""

        # # 暂时根据顺序来配对
        # paired = []
        # unpaired1 = []
        # unpaired2 = []
        # min_len = min(len(strokes1), len(strokes2))

        # for i, path in enumerate(strokes1):
        #     if i < min_len:
        #         paired.append((path, strokes2[i]))
        #     else:
        #         unpaired1.append(path)

        # if len(strokes2) > min_len:
        #     for i, path in enumerate(strokes2):
        #         if i < min_len:
        #             pass
        #         else:
        #             unpaired2.append(path)
        
        # # 根据长度匹配
        # len1 = len(strokes1)
        # len2 = len(strokes2)

        # # 提取笔画长度特征（假设_path_extract_features返回笔画长度）
        # features1 = [[len(p)] for p in strokes1]
        # features2 = [[len(p)] for p in strokes2]
        
        # # 计算距离矩阵（绝对长度差）
        # dist_matrix = np.zeros((len1, len2))
        # for i, f1 in enumerate(features1):
        #     for j, f2 in enumerate(features2):
        #         dist_matrix[i, j] = abs(f1[0] - f2[0])
        # print("11111\n", features1)
        # print("22222\n", features2)
        # print("33333\n", dist_matrix)
        # # 匈牙利算法匹配（短列表的每条笔画必须匹配长列表中的一条）
        # indices1, indices2 = linear_sum_assignment(dist_matrix)
        
        indices1, indices2 = zip(*match_strokes)
        indices1 = list(indices1)
        indices2 = list(indices2)
        
        # 生成配对结果
        paired = []
        used1 = set()
        used2 = set()
        for s_idx, l_idx in zip(indices1, indices2):
            paired.append([strokes1[s_idx], strokes2[l_idx]])
            used1.add(s_idx)
            used2.add(l_idx)

        # 未匹配路径
        unpaired1 = [p for i, p in enumerate(strokes1) if i not in used1]
        unpaired2 = [p for i, p in enumerate(strokes2) if i not in used2]

        return paired, unpaired1, unpaired2

    def _extract_path_features(self, path):
        """提取路径特征向量"""
        path = np.array(path)
        centroid = np.mean(path, axis=0)
        direction = path[-1] - path[0]
        length = len(path)
        return np.concatenate([centroid, direction, [length]])

    def generate_animations(self):
        """生成文字动画"""

        for i in range(len(self.strokes) - 1):
            start_strokes = self.strokes[i]
            end_strokes = self.strokes[i + 1]

            # 笔画配对
            paired, unpaired1, unpaired2 = self._match_paths(start_strokes, end_strokes, self.match_strokes[i])

            # 生成动画帧
            frames = self._generate_animation(self.match_strokes[i], paired, unpaired1, unpaired2)

            for j, frame in enumerate(frames):
                cv2.imwrite(f"{self.animate_output_dir}/{i + 1}_{j:02d}.png", frame)

            print(f"✅ 成功生成 {i+1} 张中间帧到 {self.animate_output_dir}/")

    def _adjust_paired(self, ori_paired, matches):
        """拆分、聚合映射笔画"""
        
        paired = clone_deep(ori_paired)
        
        if len(matches) > 1:
            # 如果一对多，多对一，拆分或聚合路径
            start_indices, end_indicates = zip(*matches)
            start_dup = find_duplicates_and_positions(start_indices)
            end_dup = find_duplicates_and_positions(end_indicates)
            print("start_dup", start_dup, "end_dup", end_dup)
            
            # 不管是拆分还是聚合，都找完整的路径先做拆分，基于match顺序
            # 完整路径为“圆”时，起始点是基于第一个match的起始点，现在认为最长的那条线要做为起始点
            # 完整路径“非圆”时，起始点为路径的起始点，按笔画顺序

            if start_dup:
                # 拆分
                for _, positions in start_dup.items():
                    full_stroke = paired[positions[0]][0]
                    full_len = len(full_stroke)
                    start_point = None
                    print("positions", positions, "full_len", full_len)
                    
                    # 判断是否是圆；圆要找起始点（这个过程可能还会重塑圆的起点、终点）
                    # 简单的判断是否是圆，起始点 & 终点 相差小于1
                    if abs(full_stroke[0][0] - full_stroke[-1][0]) < 2 and abs(full_stroke[0][1] - full_stroke[-1][1]) < 2:
                        # 找圆的终点
                        print("圆")
                        start_point = find_closest_point_manhattan(full_stroke, paired[positions[0]][1][0])
                    else:
                        start_point = full_stroke[0]
                        
                    split_total_len = 0
                        
                    for idx in positions:
                        # 计算拆分总长度
                        split_total_len += len(paired[idx][1])
                        
                    print("拆分总长度", split_total_len, "start_point", start_point)
                    been_split_len = 0
                        
                    for i, idx in enumerate(positions):
                        # 开始拆分
                        # 计算拆分长度
                        map_stroke = paired[idx][1]
                        split_len = int(full_len * len(map_stroke) / split_total_len)
                        
                        # 保证拆分完整路径
                        if i == len(positions) - 1:
                            split_len = full_len - been_split_len
                        
                        been_split_len += split_len
                        stroke = paired[idx][0]
                        index = find_index(stroke, lambda item: item[0] == start_point[0] and item[1] == start_point[1])
                        new_stroke = clone_deep(stroke)[index: index + split_len]
                        index += split_len
                        
                        print("拆分长度", split_len)
                        
                        # 如果长度不够，补长度(只有圆的时候才会)
                        if len(new_stroke) < split_len:
                            print("长度不够", split_len - len(new_stroke))
                            index = split_len - len(new_stroke)
                            new_stroke.extend(clone_deep(stroke)[:index])
                            print("new_index", index)
                        
                        if i != len(positions) - 1:
                            start_point = stroke[index]
                            print("new_start_point", start_point, len(new_stroke))

                        # 调整方向：基于拆分的线
                        paired[idx][0] = align_path_by_map(new_stroke, map_stroke)
            
            if end_dup:
                # 聚合
                print("聚合")
                for _, positions in end_dup.items():
                    full_stroke = paired[positions[0]][1]
                    full_len = len(full_stroke)
                    start_point = None
                    print("positions", positions, "full_len", full_len)
                    
                    # 判断是否是圆；圆要找起始点（这个过程可能还会重塑圆的起点、终点）
                    # 简单的判断是否是圆，起始点 & 终点 相差小于1
                    if abs(full_stroke[0][0] - full_stroke[-1][0]) < 2 and abs(full_stroke[0][1] - full_stroke[-1][1]) < 2:
                        # 找圆的终点
                        print("圆")
                        start_point = find_closest_point_manhattan(full_stroke, paired[positions[0]][0][0])
                    else:
                        start_point = full_stroke[0]
                        
                    split_total_len = 0
                        
                    for idx in positions:
                        # 计算拆分总长度
                        split_total_len += len(paired[idx][0])
                        
                    print("拆分总长度", split_total_len, "start_point", start_point)
                    been_split_len = 0
                        
                    for i, idx in enumerate(positions):
                        # 开始拆分
                        # 计算拆分长度
                        map_stroke = paired[idx][0]
                        split_len = int(full_len * len(paired[idx][0]) / split_total_len)
                        
                        # 保证拆分完整路径
                        if i == len(positions) - 1:
                            split_len = full_len - been_split_len
                        
                        been_split_len += split_len
                        stroke = paired[idx][1]
                        index = find_index(stroke, lambda item: item[0] == start_point[0] and item[1] == start_point[1])
                        new_stroke = clone_deep(stroke)[index: index + split_len]
                        index += split_len
                        
                        print("拆分长度", split_len)
                        
                        # 如果长度不够，补长度(只有圆的时候才会)
                        if len(new_stroke) < split_len:
                            print("长度不够", split_len - len(new_stroke))
                            index = split_len - len(new_stroke)
                            new_stroke.extend(clone_deep(stroke)[:index])
                            print("new_index", index)
                        
                        if i != len(positions) - 1:
                            start_point = stroke[index]
                            print("new_start_point", start_point, len(new_stroke))

                        # 调整方向：基于聚合的线
                        paired[idx][1] = align_path_by_map(new_stroke, map_stroke)

        return paired
    def _generate_animation(self, matches, ori_paired, unpaired1, unpaired2):
        """生成完整动画序列"""

        frames = []
        last_frame = None
        paired = self._adjust_paired(ori_paired, matches)

        for t in np.linspace(0, 1, int(self.num_frames * 4 / 5) if len(unpaired2) else self.num_frames):
            frame = np.zeros(self.shape, dtype=np.uint8)

            # 处理已配对路径
            for p1, p2 in paired:
                interp = self._elastic_interpolation(p1, p2, t)
                self._draw_path(frame, interp)
                last_frame = frame.copy()

            # 处理消失路径
            if t < 0.4:
                for path in unpaired1:
                    self._draw_fading_path(frame, path, 1 - 2.5 * t)

            # 加粗，反白
            kernel = np.ones((3, 3), np.uint8)
            frame = cv2.dilate(frame, kernel, iterations=3)
            # 不能简单反白
            frame = fade_threshold(frame)
            # _, frame = cv2.threshold(frame, 127, 255, cv2.THRESH_BINARY_INV)
            frame = cv2.GaussianBlur(frame, (3, 3), 0)

            frames.append(frame)

        # 先形态稳定，再添加新笔画。保证加入的笔画位置正确
        if len(unpaired2):
            for t in np.linspace(0, 1, int(self.num_frames * 1 / 5)):
                frame = last_frame.copy()

                for path in unpaired2:
                    self._draw_writing_effect(frame, path, t)
                    
                # 加粗，反白
                kernel = np.ones((3, 3), np.uint8)
                frame = cv2.dilate(frame, kernel, iterations=3)
                # 不能简单反白
                # _, frame = cv2.threshold(frame, 127, 255, cv2.THRESH_BINARY_INV)
                frame = fade_threshold(frame)
                frame = cv2.GaussianBlur(frame, (3, 3), 0)

                frames.append(frame)

        return frames

    def _elastic_interpolation(self, p1, p2, t):
        """弹性插值算法"""
        # 动态时间规整对齐
        alignment = self._dtw_align(p1, p2)

        # 插值
        result = []
        for i, j in alignment:
            x = (1 - t) * p1[i][0] + t * p2[j][0]
            y = (1 - t) * p1[i][1] + t * p2[j][1]
            result.append((x, y))

        return result

    def _dtw_align(self, p1, p2):
        """动态时间规整路径对齐"""
        # 简化实现 - 实际应用可用fastdtw库
        n, m = len(p1), len(p2)
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.linalg.norm(np.array(p1[i - 1]) - np.array(p2[j - 1]))
                dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

        # 回溯路径
        i, j = n, m
        path = []
        while i > 0 and j > 0:
            path.append((i - 1, j - 1))
            min_idx = np.argmin([dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1]])
            if min_idx == 0:
                i -= 1
            elif min_idx == 1:
                j -= 1
            else:
                i -= 1
                j -= 1

        return path[::-1]

    def _draw_path(self, img, path):
        # 绘制插值路径

        for p in path:
            img[int(p[0]), int(p[1])] = 255

    def _draw_writing_effect(self, img, path, t):
        """模拟书写效果绘制"""
        if len(path) < 2:
            return

        # 计算当前应绘制的长度
        draw_length = int(len(path) * t)
        draw_path = path[:draw_length]

        # 转换为OpenCV坐标格式
        points = np.array([(y, x) for x, y in draw_path], dtype=np.int32)

        # 绘制渐变色
        for i in range(1, len(draw_path)):
            alpha = i / len(draw_path)
            color = int(200 + 55 * alpha)
            cv2.line(
                img,
                (points[i - 1][0], points[i - 1][1]),
                (points[i][0], points[i][1]),
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_fading_path(self, img, path, alpha):
        """绘制淡入淡出效果"""
        if alpha <= 0:
            return

        points = np.array([(y, x) for x, y in path], dtype=np.int32)
        color = int(255 * alpha)

        for i in range(1, len(path)):
            cv2.line(
                img,
                (points[i - 1][0], points[i - 1][1]),
                (points[i][0], points[i][1]),
                color,
                1,
                cv2.LINE_AA,
            )

    # 辅助工具方法
    def _find_endpoints(self, skeleton):
        """
        查找骨架端点
        遍历8个方向，只有一个方向有连接的点就是端点
        """
        endpoints = []
        for x in range(1, skeleton.shape[0] - 1):
            for y in range(1, skeleton.shape[1] - 1):
                if skeleton[x, y]:
                    neighbors = 0
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx == 0 and dy == 0:
                                continue
                            if skeleton[x + dx, y + dy]:
                                neighbors += 1
                    if neighbors == 1:
                        endpoints.append((x, y, 0))
        return endpoints

    def _find_junctions(self, skeleton):
        """查找所有交叉点"""
        junctions = []
        for x in range(1, skeleton.shape[0] - 1):
            for y in range(1, skeleton.shape[1] - 1):
                if skeleton[x, y] and self._is_junction((x, y), skeleton):
                    junctions.append((x, y, 1))

        if len(junctions):
            # 临近交叉点，聚合成一个
            junctions.sort(key=lambda x: x[0] + x[1])
            sum_list = [x[0] + x[1] for x in junctions]

            groups = []
            group = []

            for i, sum in enumerate(sum_list):
                if len(group):
                    if abs(sum - group[-1][1]) <= 1:
                        group.append((i, sum, junctions[i][0], junctions[i][1]))
                    else:
                        group = [(i, sum, junctions[i][0], junctions[i][1])]
                        groups.append(group)
                else:
                    group.append((i, sum, junctions[i][0], junctions[i][1]))
                    groups.append(group)

            skew = 0
            if len(groups) != len(junctions):
                for group in groups:
                    if len(group) > 1:
                        # 找到连接其他点的点。找到x，y出现次数最多的点
                        y_points = [point[2] for point in group]
                        x_points = [point[3] for point in group]
                        most_common_y = Counter(y_points).most_common(1)[0][0]
                        most_common_x = Counter(x_points).most_common(1)[0][0]

                        for i, point in enumerate(group):
                            if point[2] == most_common_y and point[3] == most_common_x:
                                continue

                            del junctions[group[i][0] - skew]
                            skew += 1

        return junctions

    def _is_junction(self, point, skeleton):
        """判断是否为交叉点（连接数≥3）"""
        x, y = point
        count = 0
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < skeleton.shape[0] and 0 <= ny < skeleton.shape[1]:
                    if skeleton[nx, ny]:
                        count += 1
                        if count >= 3:  # 3个以上连接即为交叉点
                            return True
        return False

    def _is_endpoint(self, point, endpoints):
        """判断是否为端点"""

        return find(endpoints, lambda x: x[0] == point[0] and x[1] == point[1])

    def _get_unvisited_neighbors(self, point, skeleton, visited):
        """获取有效邻居像素"""

        neighbors = self._get_neighbors(point, skeleton)

        # 移除已访问的邻居
        neighbors = [neighbor for neighbor in neighbors if not visited[neighbor]]

        return neighbors

    def _get_neighbors(self, point, skeleton):
        """获取邻居像素"""
        x, y = point
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < skeleton.shape[0] and 0 <= ny < skeleton.shape[1]:
                    if skeleton[nx, ny]:
                        neighbors.append((nx, ny))
        return neighbors

    def _trace_branch(self, start, skeleton, endpoints, visited):
        """
        追踪骨架分支
        参数：
            start: 起始点 (row, col)
            skeleton: 骨架图像
            visited: 访问标记矩阵
        返回：
            有序路径点列表 [(x1,y1), (x2,y2), ...]
        """
        path = []
        current = start
        prev = None
        # w, h = skeleton.shape

        while True:
            # 添加到路径并标记已访问
            path.append(current)
            visited[current] = True
            neighbors = self._get_unvisited_neighbors(current, skeleton, visited)

            # 遇到端点
            endpoint = None

            if prev:
                endpoint = self._is_endpoint(current, endpoints)

            # 终止条件
            if endpoint and endpoint[2] == 0:
                # 端点终止
                break

            if not neighbors:
                break
            
            # 优先直线方向
            if len(neighbors) > 1:
                neighbors.sort(
                    key=lambda p: self._direction_priority(p, current, path, 10)
                )

            prev = current
            current = neighbors[0]  # 选择优先级最高的邻居

        # 调整路径方向。保证从左到右，从上到下
        if sum(path[0]) > sum(path[-1]):
            path.reverse()

        return path

    def _direction_priority(self, next_point, current, path_history, window_size=3):
        """
        方向优先级计算。根据路径来判断方向
        参数：
            path_history: 最近N个路径点 [(x1,y1), (x2,y2), ...]
            window_size: 考虑的历史点数
        """
        if len(path_history) < 2:
            return 0

        # 提取最近的实际移动方向（滑动窗口平均）
        window = path_history[-window_size:]
        ref_dir = self._get_smoothed_direction(window)

        # 计算候选方向
        candidate_dir = (next_point[0] - current[0], next_point[1] - current[1])

        # 计算方向一致性（带权重衰减）
        return self._direction_consistency(ref_dir, candidate_dir)

    def _get_smoothed_direction(self, points):
        """基于多点计算平滑方向"""
        if len(points) == 1:
            return (0, 0)

        # 加权平均（越近的点权重越高）
        weights = np.linspace(0.5, 1.0, len(points))
        total_weight = np.sum(weights)

        dx = (
            sum(
                (p2[0] - p1[0]) * w
                for p1, p2, w in zip(points[:-1], points[1:], weights)
            )
            / total_weight
        )
        dy = (
            sum(
                (p2[1] - p1[1]) * w
                for p1, p2, w in zip(points[:-1], points[1:], weights)
            )
            / total_weight
        )

        return (dx, dy)

    def _direction_consistency(self, ref_dir, candidate_dir):
        """
        计算方向一致性指标（0-1，越小越一致）
        改进点：
        1. 加入曲率约束
        2. 考虑像素连接性
        """

        # 归一化方向向量
        def normalize(v):
            norm = math.sqrt(v[0] ** 2 + v[1] ** 2) + 1e-6
            return (v[0] / norm, v[1] / norm)

        ref_u = normalize(ref_dir)
        cand_u = normalize(candidate_dir)

        # 1. 余弦相似度（主要指标）
        cos_sim = ref_u[0] * cand_u[0] + ref_u[1] * cand_u[1]

        # 2. 曲率惩罚项（抑制急转弯）
        curvature = math.acos(cos_sim)  # 角度差
        curve_penalty = curvature**2 / (math.pi / 4) ** 2  # 超过45°时惩罚

        # 3. 连接性奖励（优先直线连接）
        is_straight = (
            candidate_dir[0] == 0
            or candidate_dir[1] == 0
            or abs(candidate_dir[0]) == abs(candidate_dir[1])
        )
        straight_bonus = 0.1 if is_straight else 0

        return (1 - cos_sim) + curve_penalty - straight_bonus
    
    
    def stroke_font(self, seqs: list):
        """书写简体字"""
        
        simple_strokes = self.strokes[-1]
        frame = np.zeros(self.shape, dtype=np.uint8)
        name = len(self.strokes)
        max_len = max([len(s) for s in simple_strokes])
        idx = 0
        
        for i in seqs:
            stroke = simple_strokes[i]
            num_frames = int(len(stroke) / max_len  * 24)
            print(len(stroke), max_len, num_frames)
    
            for t in np.linspace(0, 1, num_frames):
                self._draw_writing_effect(frame, stroke, t)

                # 加粗，反白
                out_frame = frame.copy()
                kernel = np.ones((5, 5), np.uint8)
                out_frame = cv2.dilate(out_frame, kernel, iterations=3)
                _, out_frame = cv2.threshold(out_frame, 127, 255, cv2.THRESH_BINARY_INV)
                out_frame = cv2.GaussianBlur(out_frame, (3, 3), 0)
                
                cv2.imwrite(f"{self.animate_output_dir}/{name}_{idx:02d}.png", out_frame)
                idx += 1

    def generate_movie(self):
        """生成视频"""

        # 生成视频
        cmd = [
            "ffmpeg",
            "-framerate", "10",
            "-pattern_type", "glob",
            "-i", f"{self.animate_output_dir}/*.png",          # 输入文件
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-g", "10",
            "-keyint_min", "10",
            "-bf", "0",
            "-refs", "1",
            "-profile:v", "main",
            "-movflags", "+faststart",
            "-y",                     # 覆盖输出文件
            f"{self.output_dir}/animate.mp4"
        ]

        # 执行命令
        subprocess.run(cmd, check=True)
