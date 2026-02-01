"""
自動ラベリングシステム v3
改善版 - ROI調整、カーブ検出改善

問題点と修正:
1. ROI: 画像上部の無駄な部分を除外（上部50%をカット）
2. 進路数: 赤い壁で区切られた領域をより正確に検出
3. 角度: 壁の傾きからカーブ角度を正確に計算
4. 段階: 壁の位置関係からカーブ段階を判定
5. 距離: 前方の壁位置から距離を推定
"""

import os
import json
import glob
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict


# 定数
MAX_PATHS = 3
CURVE_DIRECTIONS = ['left', 'straight', 'right']
CURVE_STAGES = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']


class AutoLabelerV3:
    """
    改善された自動ラベリングシステム
    """
    
    def __init__(self, config=None):
        self.config = config or self._default_config()
    
    def _default_config(self):
        return {
            # 赤い壁の色範囲（HSV）- より広範囲に
            'red_lower1': np.array([0, 70, 50]),
            'red_upper1': np.array([15, 255, 255]),
            'red_lower2': np.array([155, 70, 50]),
            'red_upper2': np.array([180, 255, 255]),
            
            # ROI設定 - 画像の上部30%のみカット（広めに取る）
            'roi_top_ratio': 0.30,  # 上部30%は無視
            
            # 進路検出パラメータ
            'min_path_width': 15,  # 最小進路幅
            'wall_threshold': 10,  # 壁として認識する最小ピクセル数
            
            # カーブ検出用の行数
            'analysis_rows': 8,
        }
    
    def detect_red_walls(self, image):
        """赤い壁を検出"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 赤の2つの範囲でマスク
        red_mask1 = cv2.inRange(hsv, self.config['red_lower1'], self.config['red_upper1'])
        red_mask2 = cv2.inRange(hsv, self.config['red_lower2'], self.config['red_upper2'])
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # モルフォロジー処理でノイズ除去と穴埋め
        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        
        return red_mask
    
    def apply_roi(self, mask, height):
        """ROIを適用（上部をマスク）"""
        roi_top = int(height * self.config['roi_top_ratio'])
        roi_mask = mask.copy()
        roi_mask[:roi_top, :] = 0
        return roi_mask, roi_top
    
    def find_wall_positions(self, red_mask, row_idx):
        """
        特定の行での壁の位置を検出
        
        Returns:
            list of (start, end): 壁の区間リスト
        """
        row = red_mask[row_idx, :]
        walls = []
        in_wall = False
        start = 0
        
        for i, val in enumerate(row):
            if val > 0 and not in_wall:
                in_wall = True
                start = i
            elif val == 0 and in_wall:
                in_wall = False
                if i - start >= self.config['wall_threshold']:
                    walls.append((start, i))
        
        if in_wall:
            walls.append((start, len(row)))
        
        return walls
    
    def find_paths(self, red_mask, row_idx, width):
        """
        壁の間の進路を検出
        
        Returns:
            list of dict: 各進路の情報（中心位置、幅）
        """
        walls = self.find_wall_positions(red_mask, row_idx)
        
        if not walls:
            # 壁がない場合、画面全体が1つの進路
            return [{'center': width / 2, 'width': width, 'left_wall': None, 'right_wall': None}]
        
        paths = []
        
        # 左端から最初の壁まで
        if walls[0][0] > self.config['min_path_width']:
            path_width = walls[0][0]
            paths.append({
                'center': path_width / 2,
                'width': path_width,
                'left_wall': None,
                'right_wall': walls[0][0]
            })
        
        # 壁と壁の間
        for i in range(len(walls) - 1):
            gap_start = walls[i][1]
            gap_end = walls[i + 1][0]
            gap_width = gap_end - gap_start
            
            if gap_width >= self.config['min_path_width']:
                paths.append({
                    'center': (gap_start + gap_end) / 2,
                    'width': gap_width,
                    'left_wall': gap_start,
                    'right_wall': gap_end
                })
        
        # 最後の壁から右端まで
        if width - walls[-1][1] > self.config['min_path_width']:
            path_start = walls[-1][1]
            path_width = width - path_start
            paths.append({
                'center': path_start + path_width / 2,
                'width': path_width,
                'left_wall': path_start,
                'right_wall': None
            })
        
        return paths if paths else [{'center': width / 2, 'width': width, 'left_wall': None, 'right_wall': None}]
    
    def analyze_curve_from_walls(self, red_mask, height, width, roi_top):
        """
        壁の形状からカーブを分析
        
        複数行での壁位置を追跡し、カーブの方向・角度・段階を判定
        """
        # 分析する行（ROI内で均等に分布）
        rows = np.linspace(roi_top + 5, height - 5, self.config['analysis_rows']).astype(int)
        
        # 各行での左右の壁位置を記録
        left_wall_positions = []  # 左壁の右端
        right_wall_positions = []  # 右壁の左端
        
        for row_idx in rows:
            walls = self.find_wall_positions(red_mask, row_idx)
            
            if walls:
                # 最も左の壁の右端
                left_wall_positions.append((row_idx, walls[0][1]))
                # 最も右の壁の左端
                right_wall_positions.append((row_idx, walls[-1][0]))
            else:
                left_wall_positions.append((row_idx, 0))
                right_wall_positions.append((row_idx, width))
        
        # 壁の傾きからカーブを判定
        if len(left_wall_positions) >= 2 and len(right_wall_positions) >= 2:
            # 下（近い）から上（遠い）への変化
            left_positions = np.array([p[1] for p in left_wall_positions])
            right_positions = np.array([p[1] for p in right_wall_positions])
            
            # 左壁の傾き（正=右に広がる、負=左に狭まる）
            left_slope = (left_positions[-1] - left_positions[0]) / len(left_positions)
            # 右壁の傾き（正=右に狭まる、負=左に広がる）
            right_slope = (right_positions[-1] - right_positions[0]) / len(right_positions)
            
            # コースの中心線の傾き
            center_positions = (left_positions + right_positions) / 2
            center_slope = (center_positions[-1] - center_positions[0]) / len(center_positions)
            
            # 角度を計算（ピクセルあたりの変化量から）
            # 縦方向の距離
            vertical_dist = rows[-1] - rows[0]
            if vertical_dist > 0:
                # 角度（度）= arctan(横変化 / 縦変化)
                angle_rad = np.arctan2(center_positions[-1] - center_positions[0], vertical_dist)
                angle_deg = np.degrees(angle_rad)
            else:
                angle_deg = 0
            
            # 壁の収束/発散からもカーブを判定
            width_near = right_positions[0] - left_positions[0]  # 手前の幅
            width_far = right_positions[-1] - left_positions[-1]  # 奥の幅
            
            # 幅の変化率
            if width_near > 0:
                width_ratio = width_far / width_near
            else:
                width_ratio = 1.0
            
        else:
            angle_deg = 0
            center_slope = 0
            width_ratio = 1.0
            left_positions = np.array([0])
            right_positions = np.array([width])
        
        # 方向を判定
        if angle_deg < -5:
            direction = 'left'
        elif angle_deg > 5:
            direction = 'right'
        else:
            direction = 'straight'
        
        # 角度を正規化（0-120度）
        abs_angle = min(120, abs(angle_deg))
        
        # カーブ段階を判定
        # 壁の幅の変化と位置から判定
        center_x = width / 2
        
        # 手前と奥でのコース中心位置
        center_near = (left_positions[0] + right_positions[0]) / 2 if len(left_positions) > 0 else center_x
        center_far = (left_positions[-1] + right_positions[-1]) / 2 if len(left_positions) > 0 else center_x
        
        # 中心からのずれ
        offset_near = abs(center_near - center_x) / center_x
        offset_far = abs(center_far - center_x) / center_x
        
        if abs_angle < 5:
            stage = 'not_curve'
        elif width_ratio < 0.7:
            # 奥が狭くなる = カーブに入っていく
            if offset_near < 0.2:
                stage = 'before'
            else:
                stage = 'entering'
        elif width_ratio > 1.3:
            # 奥が広がる = カーブから出ていく
            if offset_far < 0.2:
                stage = 'after'
            else:
                stage = 'exiting'
        else:
            # 幅があまり変わらない
            if offset_near > 0.3 or offset_far > 0.3:
                stage = 'middle'
            else:
                stage = 'not_curve'
        
        # 距離を推定
        if stage in ['middle', 'entering', 'exiting']:
            distance = -1.0  # カーブ中
        elif stage == 'before':
            # 幅の変化率から距離を推定
            distance = max(0.1, min(1.0, width_ratio))
        else:
            distance = 1.0
        
        return {
            'direction': direction,
            'angle': abs_angle,
            'stage': stage,
            'distance': distance,
            'debug': {
                'center_slope': center_slope,
                'width_ratio': width_ratio,
                'offset_near': offset_near,
                'offset_far': offset_far,
            }
        }
    
    def process_image(self, image_path):
        """画像を処理してラベルを生成"""
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # 赤い壁を検出
        red_mask = self.detect_red_walls(image)
        
        # ROIを適用
        roi_mask, roi_top = self.apply_roi(red_mask, height)
        
        # 画像下部での進路を検出（車に近い位置）
        bottom_row = height - 10
        paths_at_bottom = self.find_paths(roi_mask, bottom_row, width)
        
        # 画像中央での進路も確認（分岐の検出用）
        middle_row = (roi_top + height) // 2
        paths_at_middle = self.find_paths(roi_mask, middle_row, width)
        
        # 進路数は下部と中央の最大値
        num_paths = max(len(paths_at_bottom), len(paths_at_middle))
        num_paths = min(num_paths, MAX_PATHS)
        
        # 各進路を分析
        path_infos = []
        
        # メイン進路（最も幅が広い、または中央に近い）
        main_paths = sorted(paths_at_bottom, key=lambda p: -p['width'])[:num_paths]
        
        for i, path in enumerate(main_paths):
            # この進路周辺のカーブを分析
            curve_info = self.analyze_curve_from_walls(roi_mask, height, width, roi_top)
            
            path_info = {
                'direction': curve_info['direction'],
                'angle': round(curve_info['angle'], 1),
                'stage': curve_info['stage'],
                'distance': round(curve_info['distance'], 2),
                'valid': True,
                'center_x': path['center'],
                'width': path['width'],
            }
            path_infos.append(path_info)
        
        # 足りない分はダミー
        while len(path_infos) < MAX_PATHS:
            path_infos.append({
                'direction': 'straight',
                'angle': 0.0,
                'stage': 'not_curve',
                'distance': 1.0,
                'valid': False,
            })
        
        # 信頼度（赤ピクセルの割合）
        roi_area = (height - roi_top) * width
        red_in_roi = np.sum(roi_mask > 0)
        confidence = min(1.0, red_in_roi / (roi_area * 0.1)) if roi_area > 0 else 0
        
        return {
            'num_paths': num_paths,
            'paths': path_infos,
            'confidence': round(confidence, 2)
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
        print(f"Number of paths: {dict(num_paths_dist)}")
        print(f"Direction: {dict(direction_dist)}")
        print(f"Stage: {dict(stage_dist)}")
        if angles:
            print(f"Angle - Mean: {np.mean(angles):.1f}°, Max: {np.max(angles):.1f}°, Min: {np.min(angles):.1f}°")
    
    def visualize_detection(self, image_path, save_path=None):
        """検出結果を可視化"""
        image = cv2.imread(image_path)
        if image is None:
            return
        
        height, width = image.shape[:2]
        
        red_mask = self.detect_red_walls(image)
        roi_mask, roi_top = self.apply_roi(red_mask, height)
        
        result = self.process_image(image_path)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 元画像 + ROIライン
        img_with_roi = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        cv2.line(img_with_roi, (0, roi_top), (width, roi_top), (255, 255, 0), 2)
        cv2.putText(img_with_roi, "ROI Start", (5, roi_top - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        axes[0, 0].imshow(img_with_roi)
        axes[0, 0].set_title('Original + ROI')
        axes[0, 0].axis('off')
        
        # 赤マスク（生）
        axes[0, 1].imshow(red_mask, cmap='gray')
        axes[0, 1].axhline(y=roi_top, color='yellow', linewidth=2)
        axes[0, 1].set_title('Red Mask (Raw)')
        axes[0, 1].axis('off')
        
        # ROI適用後マスク
        axes[0, 2].imshow(roi_mask, cmap='gray')
        axes[0, 2].set_title('Red Mask (ROI Applied)')
        axes[0, 2].axis('off')
        
        # 進路検出
        path_vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        
        # 複数行での進路を表示
        rows_to_show = np.linspace(roi_top + 5, height - 5, 5).astype(int)
        for row_idx in rows_to_show:
            paths = self.find_paths(roi_mask, row_idx, width)
            for i, path in enumerate(paths[:MAX_PATHS]):
                color = colors[i % len(colors)]
                left = int(path['center'] - path['width'] / 2)
                right = int(path['center'] + path['width'] / 2)
                cv2.line(path_vis, (left, row_idx), (right, row_idx), color, 2)
        
        axes[1, 0].imshow(path_vis)
        axes[1, 0].set_title(f"Paths Detection (num={result['num_paths'] if result else '?'})")
        axes[1, 0].axis('off')
        
        # 壁の追跡
        track_vis = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        rows = np.linspace(roi_top + 5, height - 5, self.config['analysis_rows']).astype(int)
        
        for row_idx in rows:
            walls = self.find_wall_positions(roi_mask, row_idx)
            for start, end in walls:
                cv2.line(track_vis, (start, row_idx), (end, row_idx), (255, 0, 0), 2)
                # 壁の中心点
                center = (start + end) // 2
                cv2.circle(track_vis, (center, row_idx), 3, (0, 255, 255), -1)
        
        cv2.line(track_vis, (0, roi_top), (width, roi_top), (255, 255, 0), 2)
        axes[1, 1].imshow(track_vis)
        axes[1, 1].set_title('Wall Tracking')
        axes[1, 1].axis('off')
        
        # 結果テキスト
        if result:
            result_text = f"Num Paths: {result['num_paths']}\n"
            result_text += f"Confidence: {result['confidence']:.0%}\n\n"
            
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
        
        plt.suptitle(os.path.basename(image_path), fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100)
            print(f"Saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return result


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Auto-labeler v3 (Improved)')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--output', type=str, default='labels_v3.json')
    parser.add_argument('--visualize', type=str, default=None)
    parser.add_argument('--sample_vis', type=int, default=0)
    parser.add_argument('--eval_images', action='store_true', 
                        help='Visualize images from last evaluation')
    
    args = parser.parse_args()
    
    labeler = AutoLabelerV3()
    
    if args.visualize:
        labeler.visualize_detection(args.visualize, 'auto_label_v3_debug.png')
    elif args.eval_images:
        # 評価で使った画像を可視化
        eval_files = glob.glob('evaluation_v2_*.json')
        if eval_files:
            with open(sorted(eval_files)[-1], 'r') as f:
                eval_data = json.load(f)
            
            os.makedirs('eval_debug', exist_ok=True)
            for img_name in eval_data.get('individual_scores', {}).keys():
                img_path = os.path.join(args.images_dir, img_name)
                if os.path.exists(img_path):
                    save_path = f"eval_debug/{img_name.replace('.jpg', '.png')}"
                    labeler.visualize_detection(img_path, save_path)
    elif args.sample_vis > 0:
        import random
        image_files = glob.glob(os.path.join(args.images_dir, "*.jpg"))
        samples = random.sample(image_files, min(args.sample_vis, len(image_files)))
        
        os.makedirs('auto_label_v3_samples', exist_ok=True)
        for i, img_path in enumerate(samples):
            save_path = f'auto_label_v3_samples/sample_{i+1}.png'
            labeler.visualize_detection(img_path, save_path)
    else:
        labeler.process_directory(args.images_dir, args.output)


if __name__ == "__main__":
    main()
