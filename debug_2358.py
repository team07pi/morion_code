"""
2358画像のdetect_branches分析デバッグ
"""
import sys
sys.path.insert(0, '.')
import cv2
import numpy as np
from auto_labeler_v4 import AutoLabelerV4

labeler = AutoLabelerV4()

# 画像読み込み
image = cv2.imread('images/2358_cam_image_array_.jpg')
height, width = image.shape[:2]

# 赤い壁を検出
red_mask = labeler.detect_red_walls(image)

# ROIを適用
roi_mask, roi_top = labeler.apply_roi(red_mask, height)

print(f"Image: {width}x{height}, ROI top: {roi_top}")

# detect_branchesと同じ行を分析
rows = np.linspace(roi_top + 5, height - 5, labeler.config['analysis_rows']).astype(int)
print(f"Analyzing {len(rows)} rows: {rows}")
print()

# 各行での壁を分析
walls_per_row = []
for row_idx in rows:
    walls = labeler.find_wall_segments(roi_mask, row_idx)
    merged_walls = labeler._merge_close_walls(walls)
    walls_per_row.append(merged_walls)
    print(f"y={row_idx:3d}: raw={len(walls)} merged={len(merged_walls)} -> {merged_walls}")

print()

# multi_wall_count計算
multi_wall_count_all = sum(1 for walls in walls_per_row if len(walls) >= 2)
print(f"multi_wall_count_all (merged >= 2): {multi_wall_count_all}")
print(f"Condition (>= 2): {multi_wall_count_all >= 2}")

# _detect_branch_pathsの結果
branch_paths = labeler._detect_branch_paths(walls_per_row, width)
print(f"branch_paths: {len(branch_paths)} paths")
for i, path in enumerate(branch_paths):
    print(f"  Path {i}: {path}")
