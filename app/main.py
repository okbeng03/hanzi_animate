import os
import cv2
import numpy as np
from .libs.morph_by_path_interpolation_thinning import SkeletonAnimator
from .libs.img_base import robust_read

def generate_morph_frames(input_dir: str, output_dir: str, match_strokes: list, simple_seqs: list, n_frames: int = 50):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(current_dir, input_dir)
    
    assert os.path.exists(input_dir), f"{input_dir}目录不存在"
        
    output_dir = os.path.join(current_dir, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    animator = SkeletonAnimator(input_dir, output_dir, match_strokes, n_frames)
    animator.find_strokes()
    
    # 生成动画帧
    animator.generate_animations()
    
    # 书写简体字
    animator.stroke_font(simple_seqs)
    
    # 生成视频
    animator.generate_movie()


# generate_morph_frames("assets/ri", "outputs/tps/ri", [
#     [[0, 0]],
#     [[0, 0], [0, 1]],
#     [[0, 0], [1, 0], [2, 1]],
#     [[0, 1], [0, 3], [0, 0], [1, 2]]
# ], [0, 1, 2, 3])

generate_morph_frames("assets/yue", "outputs/tps/yue", [
    [[0, 0], [1, 2]],
    [[0, 0], [1, 1], [2, 2]],
    [[0, 0], [1, 1], [2, 2]],
    [[0, 0], [0, 1], [1, 2], [2, 3]]
], [0, 1, 2, 3])
