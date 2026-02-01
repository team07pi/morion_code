"""問題画像の詳細分析"""
import cv2
import numpy as np
from auto_labeler_v4 import AutoLabelerV4

labeler = AutoLabelerV4()

# 問題画像を分析
problem_images = [
    ('4345_cam_image_array_.jpg', 'direction wrong (correct: left, output: right)'),
    ('1065_cam_image_array_.jpg', 'num_paths wrong (correct: 2, output: 1)'),
    ('2358_cam_image_array_.jpg', 'num_paths wrong (correct: 2, output: 1)'),
]

for img_name, issue in problem_images:
    img = cv2.imread(f'images/{img_name}')
    if img is None:
        print(f'{img_name}: File not found')
        continue
    
    h, w = img.shape[:2]
    red_mask = labeler.detect_red_walls(img)
    roi_mask, roi_top = labeler.apply_roi(red_mask, h)
    wall_data = labeler.track_walls_across_rows(roi_mask, h, w, roi_top)
    result = labeler.analyze_image(img)
    
    print(f'\n{"="*60}')
    print(f'{img_name}')
    print(f'Issue: {issue}')
    print(f'{"="*60}')
    
    print(f'\nResult: num_paths={result["num_paths"]}, direction={result["paths"][0]["direction"]}, angle={result["paths"][0]["angle"]:.1f}')
    
    print(f'\nWall tracking data:')
    print(f'  {"y":>4}  [L|R]  {"left":>4}-{"right":>4}  {"width":>5}')
    print('-' * 40)
    
    for i, row in enumerate(wall_data['rows']):
        left = wall_data['left_wall'][i]
        right = wall_data['right_wall'][i]
        has_l = "L" if wall_data['has_left_wall'][i] else "-"
        has_r = "R" if wall_data['has_right_wall'][i] else "-"
        path_width = right - left
        center = (left + right) / 2
        print(f'  {row:4.0f}  [{has_l}|{has_r}]  {left:4.0f}-{right:4.0f}  w={path_width:3.0f}  c={center:.0f}')
    
    # 中心線の傾き分析
    centers = [(wall_data['left_wall'][i] + wall_data['right_wall'][i]) / 2 
               for i in range(len(wall_data['rows']))]
    
    # 上と下の中心位置を比較
    top_center = np.mean(centers[:3])
    bottom_center = np.mean(centers[-3:])
    center_shift = bottom_center - top_center
    
    print(f'\nCenter analysis:')
    print(f'  Top center (avg of first 3): {top_center:.1f}')
    print(f'  Bottom center (avg of last 3): {bottom_center:.1f}')
    print(f'  Center shift (bottom - top): {center_shift:.1f}')
    print(f'  -> If positive: curve going RIGHT')
    print(f'  -> If negative: curve going LEFT')
    
    # 壁セグメント分析（分岐検出用）
    print(f'\nWall segments per row (bottom half):')
    rows = np.linspace(roi_top + 5, h - 5, 10).astype(int)
    for row_idx in rows[5:]:
        walls = labeler.find_wall_segments(roi_mask, row_idx)
        merged = labeler._merge_close_walls(walls)
        print(f'  y={row_idx}: raw={len(walls)} walls, merged={len(merged)} walls')
        for i, wall in enumerate(walls):
            print(f'    wall{i}: {wall[0]}-{wall[1]} (w={wall[1]-wall[0]})')
