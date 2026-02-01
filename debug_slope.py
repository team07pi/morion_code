"""center_slopeのデバッグ"""
from auto_labeler_v4 import AutoLabelerV4
import cv2
import numpy as np

labeler = AutoLabelerV4()

test_images = ['4856', '4345', '6590', '115', '2791']

for img_id in test_images:
    img_path = f'images/{img_id}_cam_image_array_.jpg'
    image = cv2.imread(img_path)
    if image is None:
        continue
    
    h, w = image.shape[:2]
    red = labeler.detect_red_walls(image)
    roi, roi_top = labeler.apply_roi(red, h)
    wall_data = labeler.track_walls_across_rows(roi, h, w, roi_top)
    
    # center_slopeを計算
    left = np.array(wall_data['left_wall'])
    right = np.array(wall_data['right_wall'])
    has_left = np.array(wall_data['has_left_wall'])
    has_right = np.array(wall_data['has_right_wall'])
    
    valid = has_left & has_right
    center = (left + right) / 2
    slope = np.polyfit(range(len(center)), center, 1)[0]
    
    result = labeler.analyze_image(img_path)
    path = result['paths'][0]
    print(f"{img_id}: center_slope={slope:.2f}, valid={np.sum(valid)}, dir={path['direction']}, angle={path['angle']:.1f}")
