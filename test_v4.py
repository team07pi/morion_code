"""問題画像でv4をテスト"""
import cv2
import numpy as np
from auto_labeler_v4 import AutoLabelerV4

labeler = AutoLabelerV4()

# 問題の画像をテスト
problem_images = ['4799_cam_image_array_.jpg', '1130_cam_image_array_.jpg', '4578_cam_image_array_.jpg']

for img_name in problem_images:
    img_path = f'images/{img_name}'
    result = labeler.analyze_image(img_path)
    if result:
        print(f'\n=== {img_name} ===')
        print(f'num_paths: {result["num_paths"]}')
        print(f'confidence: {result["confidence"]:.2f}')
        for i, path in enumerate(result['paths']):
            if path['valid']:
                print(f'Path {i+1}: {path["direction"]}, angle={path["angle"]:.1f}, stage={path["stage"]}')
                print(f'         center={path.get("center", 0):.0f}, width={path.get("width", 0):.0f}')
