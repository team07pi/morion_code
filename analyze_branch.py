"""問題画像の分岐検知を分析"""
import cv2
import numpy as np
from auto_labeler_v4 import AutoLabelerV4

labeler = AutoLabelerV4()

# 問題画像を分析 + 前回のテスト画像
images = ['4799_cam_image_array_.jpg', '5492_cam_image_array_.jpg', '2903_cam_image_array_.jpg', '813_cam_image_array_.jpg']

for img_name in images:
    img = cv2.imread(f'images/{img_name}')
    h, w = img.shape[:2]
    red_mask = labeler.detect_red_walls(img)
    roi_mask, roi_top = labeler.apply_roi(red_mask, h)
    
    print(f'\n=== {img_name} ===')
    
    # 各行の壁セグメントを確認
    rows = np.linspace(roi_top + 5, h - 5, 10).astype(int)
    for row_idx in rows[-5:]:  # 下半分の5行
        walls = labeler.find_wall_segments(roi_mask, row_idx)
        main_path = labeler._find_main_path_from_walls(walls, w)
        print(f'  y={row_idx}: walls={len(walls)}')
        for i, wall in enumerate(walls):
            print(f'    wall{i}: {wall[0]}-{wall[1]} (w={wall[1]-wall[0]})')
        print(f'    main_path: center={main_path["center"]:.0f}, width={main_path["width"]:.0f}')
