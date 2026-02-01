"""
自動ラベリングシステム v2
新しい指標に対応:
- 進路の数（分岐点）
- 各進路のカーブ方向
- 各進路のカーブ角度
- 各進路のカーブ段階
- 各進路のカーブ距離
"""

import os
import json
import glob
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import ndimage
from collections import defaultdict


# 定数
MAX_PATHS = 3
CURVE_DIRECTIONS = ['left', 'straight', 'right']
CURVE_STAGES = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']


class AutoLabelerV2:
    """
    画像処理ベースの自動ラベリングシステム v2
    赤い壁を検出して進路を分析
    """
    
    def __init__(self, config=None):
        self.config = config or self._default_config()
    
    def _default_config(self):
        return {
            # 赤い壁の色範囲（HSV）
            'red_lower1': np.array([0, 100, 50]),
            'red_upper1': np.array([10, 255, 255]),
            'red_lower2': np.array([160, 100, 50]),
            'red_upper2': np.array([180, 255, 255]),
            # 黒いコースの色範囲
            'black_lower': np.array([0, 0, 0]),
            'black_upper': np.array([180, 100, 80]),
            # ROI設定
            'roi_top_ratio': 0.2,
            # 分析パラメータ
            'min_path_width': 20,  # 最小進路幅（ピクセル）
            'curve_detection_rows': 5,  # カーブ検出に使用する行数
        }
    
    def preprocess_image(self, image):
        """画像の前処理"""
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        return blurred
    
    def detect_red_walls(self, image):
        """赤い壁を検出"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        red_mask1 = cv2.inRange(hsv, self.config['red_lower1'], self.config['red_upper1'])
        red_mask2 = cv2.inRange(hsv, self.config['red_lower2'], self.config['red_upper2'])
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        
        return red_mask
    
    def detect_course(self, image, red_mask):
        """コース（走行可能領域）を検出"""
        # 赤くない部分がコース候補
        course_mask = cv2.bitwise_not(red_mask)
        
        # ノイズ除去
        kernel = np.ones((3, 3), np.uint8)
        course_mask = cv2.morphologyEx(course_mask, cv2.MORPH_OPEN, kernel)
        
        return course_mask
    
    def find_paths_at_row(self, course_mask, row_idx):
        """特定の行での進路（走行可能な区間）を検出"""
        row = course_mask[row_idx, :]
        
        # 連続した走行可能領域を見つける
        paths = []
        in_path = False
        start = 0
        
        for i, val in enumerate(row):
            if val > 0 and not in_path:
                in_path = True
                start = i
            elif val == 0 and in_path:
                in_path = False
                if i - start >= self.config['min_path_width']:
                    paths.append((start, i))
        
        if in_path and len(row) - start >= self.config['min_path_width']:
            paths.append((start, len(row)))
        
        return paths
    
    def analyze_path_curve(self, course_mask, path_center_x, height, width):
        """
        進路のカーブを分析
        
        Returns:
            dict: カーブ情報
        """
        roi_top = int(height * self.config['roi_top_ratio'])
        
        # 複数行でのパス位置を追跡
        path_positions = []
        rows_to_check = np.linspace(roi_top, height - 10, self.config['curve_detection_rows']).astype(int)
        
        for row_idx in rows_to_check:
            paths = self.find_paths_at_row(course_mask, row_idx)
            
            # 現在のパス位置に最も近いパスを選択
            if paths:
                closest_path = min(paths, key=lambda p: abs((p[0] + p[1]) / 2 - path_center_x))
                center = (closest_path[0] + closest_path[1]) / 2
                path_positions.append((row_idx, center))
        
        if len(path_positions) < 2:
            return {
                'direction': 'straight',
                'angle': 0.0,
                'stage': 'not_curve',
                'distance': 1.0,
            }
        
        # パスの位置変化から方向と角度を計算
        positions = np.array(path_positions)
        rows = positions[:, 0]
        centers = positions[:, 1]
        
        # 線形回帰で傾きを計算
        if len(rows) >= 2:
            # 下（近い）から上（遠い）への変化
            dx = centers[-1] - centers[0]  # 上端 - 下端
            dy = rows[0] - rows[-1]  # 行番号は上が小さいので逆
            
            if dy > 0:
                angle_rad = np.arctan2(dx, dy)
                angle_deg = np.degrees(angle_rad)
            else:
                angle_deg = 0
        else:
            angle_deg = 0
        
        # 方向を判定
        if angle_deg < -10:
            direction = 'left'
        elif angle_deg > 10:
            direction = 'right'
        else:
            direction = 'straight'
        
        # 角度を正規化（0-120度）
        abs_angle = min(120, abs(angle_deg))
        
        # カーブ段階を判定
        # 位置変化の分散で判定
        center_variance = np.var(centers)
        center_range = np.max(centers) - np.min(centers)
        
        if center_range < 20:
            stage = 'not_curve'
        elif abs(centers[0] - width/2) > width * 0.3:
            # 画像下部が中心から離れている
            if center_range > 50:
                stage = 'exiting'
            else:
                stage = 'after'
        elif abs(centers[-1] - width/2) > width * 0.3:
            # 画像上部が中心から離れている
            if center_range > 50:
                stage = 'entering'
            else:
                stage = 'before'
        else:
            stage = 'middle'
        
        # カーブまでの距離（正規化）
        if stage in ['middle', 'entering', 'exiting']:
            distance = -1.0  # カーブ中
        elif stage == 'before':
            # 上部のパス位置から距離を推定
            distance = max(0, min(1, 1 - center_range / (width * 0.5)))
        else:
            distance = 1.0  # カーブ後
        
        return {
            'direction': direction,
            'angle': abs_angle,
            'stage': stage,
            'distance': distance,
        }
    
    def process_image(self, image_path):
        """
        画像を処理してラベルを生成
        """
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # 前処理
        preprocessed = self.preprocess_image(image)
        
        # 赤い壁を検出
        red_mask = self.detect_red_walls(preprocessed)
        
        # コースを検出
        course_mask = self.detect_course(preprocessed, red_mask)
        
        # 画像下部（車に近い位置）での進路を検出
        bottom_row = height - 20
        paths = self.find_paths_at_row(course_mask, bottom_row)
        
        num_paths = min(len(paths), MAX_PATHS)
        
        if num_paths == 0:
            # 進路が検出されない場合
            return {
                'num_paths': 1,
                'paths': [
                    {
                        'direction': 'straight',
                        'angle': 0.0,
                        'stage': 'not_curve',
                        'distance': 1.0,
                        'valid': True
                    }
                ] + [
                    {'direction': 'straight', 'angle': 0.0, 'stage': 'not_curve', 
                     'distance': 1.0, 'valid': False}
                    for _ in range(MAX_PATHS - 1)
                ],
                'confidence': 0.0
            }
        
        # 各進路を分析
        path_infos = []
        for i, (start, end) in enumerate(paths[:MAX_PATHS]):
            center_x = (start + end) / 2
            
            curve_info = self.analyze_path_curve(course_mask, center_x, height, width)
            curve_info['valid'] = True
            curve_info['center_x'] = center_x
            curve_info['width'] = end - start
            
            path_infos.append(curve_info)
        
        # 残りの進路はダミー
        while len(path_infos) < MAX_PATHS:
            path_infos.append({
                'direction': 'straight',
                'angle': 0.0,
                'stage': 'not_curve',
                'distance': 1.0,
                'valid': False,
                'center_x': 0,
                'width': 0
            })
        
        # 信頼度
        red_pixels = np.sum(red_mask > 0)
        total_pixels = height * width
        confidence = min(1.0, red_pixels / (total_pixels * 0.05))
        
        return {
            'num_paths': num_paths,
            'paths': path_infos,
            'confidence': confidence
        }
    
    def process_directory(self, images_dir, output_file, show_progress=True):
        """ディレクトリ内の全画像を処理"""
        image_files = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg")),
            key=lambda x: int(os.path.basename(x).split('_')[0]) if os.path.basename(x).split('_')[0].isdigit() else 0
        )
        
        print(f"Processing {len(image_files)} images...")
        
        labels = {}
        iterator = tqdm(image_files) if show_progress else image_files
        
        for img_path in iterator:
            img_name = os.path.basename(img_path)
            result = self.process_image(img_path)
            
            if result:
                labels[img_name] = result
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)
        
        print(f"\nLabels saved to {output_file}")
        print(f"Total labeled: {len(labels)}")
        
        self._print_statistics(labels)
        
        return labels
    
    def _print_statistics(self, labels):
        """統計情報を表示"""
        if not labels:
            return
        
        num_paths_dist = defaultdict(int)
        direction_dist = defaultdict(int)
        stage_dist = defaultdict(int)
        
        angles = []
        
        for label in labels.values():
            num_paths_dist[label['num_paths']] += 1
            
            for path in label['paths']:
                if path.get('valid', True):
                    direction_dist[path['direction']] += 1
                    stage_dist[path['stage']] += 1
                    angles.append(path['angle'])
        
        print(f"\n=== Statistics ===")
        print(f"Number of paths distribution: {dict(num_paths_dist)}")
        print(f"Direction distribution: {dict(direction_dist)}")
        print(f"Stage distribution: {dict(stage_dist)}")
        if angles:
            print(f"Average angle: {np.mean(angles):.1f}°")
            print(f"Max angle: {np.max(angles):.1f}°")
    
    def visualize_detection(self, image_path, save_path=None):
        """検出結果を可視化"""
        image = cv2.imread(image_path)
        if image is None:
            return
        
        height, width = image.shape[:2]
        
        preprocessed = self.preprocess_image(image)
        red_mask = self.detect_red_walls(preprocessed)
        course_mask = self.detect_course(preprocessed, red_mask)
        
        result = self.process_image(image_path)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 元画像
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        # 赤マスク
        axes[0, 1].imshow(red_mask, cmap='gray')
        axes[0, 1].set_title('Red Walls')
        axes[0, 1].axis('off')
        
        # コースマスク
        axes[0, 2].imshow(course_mask, cmap='gray')
        axes[0, 2].set_title('Course Area')
        axes[0, 2].axis('off')
        
        # 進路検出結果
        path_vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # RGB
        
        bottom_row = height - 20
        paths = self.find_paths_at_row(course_mask, bottom_row)
        
        for i, (start, end) in enumerate(paths[:MAX_PATHS]):
            color = colors[i % len(colors)]
            cv2.rectangle(path_vis, (start, bottom_row - 10), (end, bottom_row + 10), color, 2)
            cv2.putText(path_vis, f"Path {i+1}", (start, bottom_row - 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        axes[1, 0].imshow(path_vis)
        axes[1, 0].set_title(f'Detected Paths ({len(paths)})')
        axes[1, 0].axis('off')
        
        # 進路追跡
        track_vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        roi_top = int(height * self.config['roi_top_ratio'])
        rows = np.linspace(roi_top, height - 10, 10).astype(int)
        
        for row_idx in rows:
            paths_at_row = self.find_paths_at_row(course_mask, row_idx)
            for start, end in paths_at_row:
                center = int((start + end) / 2)
                cv2.circle(track_vis, (center, row_idx), 3, (0, 255, 0), -1)
        
        axes[1, 1].imshow(track_vis)
        axes[1, 1].set_title('Path Tracking')
        axes[1, 1].axis('off')
        
        # 結果テキスト
        if result:
            result_text = f"Num Paths: {result['num_paths']}\n\n"
            for i, path in enumerate(result['paths']):
                if path.get('valid', True):
                    result_text += f"Path {i+1}:\n"
                    result_text += f"  Direction: {path['direction']}\n"
                    result_text += f"  Angle: {path['angle']:.1f}°\n"
                    result_text += f"  Stage: {path['stage']}\n"
                    dist_str = "In curve" if path['distance'] < 0 else f"{path['distance']:.2f}"
                    result_text += f"  Distance: {dist_str}\n\n"
        else:
            result_text = "Failed to process"
        
        axes[1, 2].text(0.05, 0.95, result_text, transform=axes[1, 2].transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 2].axis('off')
        axes[1, 2].set_title('Analysis Result')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return result


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Auto-labeler v2')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--output', type=str, default='labels_v2.json')
    parser.add_argument('--visualize', type=str, default=None)
    parser.add_argument('--sample_vis', type=int, default=0)
    
    args = parser.parse_args()
    
    labeler = AutoLabelerV2()
    
    if args.visualize:
        labeler.visualize_detection(args.visualize, 'auto_label_v2_debug.png')
    elif args.sample_vis > 0:
        import random
        image_files = glob.glob(os.path.join(args.images_dir, "*.jpg"))
        samples = random.sample(image_files, min(args.sample_vis, len(image_files)))
        
        os.makedirs('auto_label_v2_samples', exist_ok=True)
        for i, img_path in enumerate(samples):
            save_path = f'auto_label_v2_samples/sample_{i+1}.png'
            labeler.visualize_detection(img_path, save_path)
    else:
        labeler.process_directory(args.images_dir, args.output)


if __name__ == "__main__":
    main()
