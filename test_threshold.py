"""
閾値を変えた場合の影響を確認
"""

import json
import cv2
import numpy as np
from auto_labeler_v4 import AutoLabelerV4

# 7.93評価時の画像リスト
with open('pipeline_work/label_eval_v4_20260127_054014.json', 'r') as f:
    best_eval = json.load(f)

images = list(best_eval['evaluations'].keys())

labeler = AutoLabelerV4()

print("=== 閾値を1.0に変更した場合 ===\n")

for img in images:
    # 7.93時の結果
    old_direction = best_eval['evaluations'][img]['label']['paths'][0]['direction']
    
    # 画像分析
    image = cv2.imread(f"images/{img}")
    h, w = image.shape[:2]
    red_mask = labeler.detect_red_walls(image)
    roi_mask, roi_top = labeler.apply_roi(red_mask, h)
    wall_data = labeler.track_walls_across_rows(roi_mask, h, w, roi_top)
    
    left_walls = np.array(wall_data['left_wall'])
    right_walls = np.array(wall_data['right_wall'])
    center = (left_walls + right_walls) / 2
    center_slope = np.polyfit(range(len(center)), center, 1)[0]
    
    # 閾値1.5の場合
    if center_slope > 1.5:
        dir_15 = 'right'
    elif center_slope < -1.5:
        dir_15 = 'left'
    else:
        dir_15 = 'straight'
    
    # 閾値1.0の場合
    if center_slope > 1.0:
        dir_10 = 'right'
    elif center_slope < -1.0:
        dir_10 = 'left'
    else:
        dir_10 = 'straight'
    
    match_15 = "✓" if dir_15 == old_direction else "✗"
    match_10 = "✓" if dir_10 == old_direction else "✗"
    
    print(f"{img}: slope={center_slope:.2f}")
    print(f"  7.93: {old_direction} | 閾値1.5: {dir_15} {match_15} | 閾値1.0: {dir_10} {match_10}")
