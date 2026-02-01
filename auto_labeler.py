"""
自動ラベリングシステム
画像処理を使用して、トラック画像から自動的にラベルを生成します。

これにより教師なし学習が可能になります：
1. 画像からライン検出
2. ラインの位置・角度から自動ラベル生成
3. 自動生成ラベルでモデル学習
4. ユーザーによる評価・フィードバック
"""

import os
import json
import glob
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt


class AutoLabeler:
    """
    画像処理ベースの自動ラベリングシステム
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: 設定辞書（色閾値、ROIなど）
        """
        self.config = config or self._default_config()
    
    def _default_config(self):
        """デフォルト設定"""
        return {
            # ライン検出用の色範囲（HSV）
            # 赤い壁を検出（HSVで赤は0付近と180付近の両方）
            'red_lower1': np.array([0, 100, 50]),
            'red_upper1': np.array([10, 255, 255]),
            'red_lower2': np.array([160, 100, 50]),
            'red_upper2': np.array([180, 255, 255]),
            # 黒いコースを検出（明度が低い部分）
            'black_lower': np.array([0, 0, 0]),
            'black_upper': np.array([180, 255, 80]),
            # ROI（関心領域）- 画像の下半分を使用
            'roi_top_ratio': 0.3,  # 上部30%は無視（壁が見えやすいように調整）
            # カニー法のパラメータ
            'canny_low': 50,
            'canny_high': 150,
            # ハフ変換のパラメータ
            'hough_threshold': 20,
            'hough_min_line_length': 15,
            'hough_max_line_gap': 15,
        }
    
    def preprocess_image(self, image):
        """
        画像の前処理
        
        Args:
            image: BGR画像（numpy array）
        
        Returns:
            処理済み画像
        """
        # ガウシアンブラー
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        return blurred
    
    def detect_lines_color(self, image):
        """
        色ベースでラインを検出（赤い壁を検出）
        
        Args:
            image: BGR画像
        
        Returns:
            ラインのマスク画像
        """
        # HSVに変換
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 赤い壁を検出（赤はHSVで0付近と180付近）
        red_mask1 = cv2.inRange(hsv, 
                                 self.config['red_lower1'], 
                                 self.config['red_upper1'])
        red_mask2 = cv2.inRange(hsv, 
                                 self.config['red_lower2'], 
                                 self.config['red_upper2'])
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # ノイズ除去
        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        
        return red_mask
    
    def detect_black_course(self, image):
        """
        黒いコースを検出
        
        Args:
            image: BGR画像
        
        Returns:
            コースのマスク画像
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 黒いコースを検出
        black_mask = cv2.inRange(hsv,
                                  self.config['black_lower'],
                                  self.config['black_upper'])
        
        # ノイズ除去
        kernel = np.ones((3, 3), np.uint8)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
        
        return black_mask
    
    def detect_lines_edge(self, image):
        """
        エッジベースでラインを検出
        
        Args:
            image: BGR画像
        
        Returns:
            エッジ画像
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 
                          self.config['canny_low'], 
                          self.config['canny_high'])
        return edges
    
    def apply_roi(self, image):
        """
        関心領域（ROI）を適用
        
        Args:
            image: 入力画像
        
        Returns:
            ROIが適用された画像
        """
        height = image.shape[0]
        roi_top = int(height * self.config['roi_top_ratio'])
        
        mask = np.zeros_like(image)
        mask[roi_top:, :] = 255
        
        return cv2.bitwise_and(image, mask)
    
    def find_line_segments(self, edge_image):
        """
        ハフ変換でライン検出
        
        Args:
            edge_image: エッジ画像
        
        Returns:
            検出されたライン [(x1, y1, x2, y2), ...]
        """
        lines = cv2.HoughLinesP(
            edge_image,
            rho=1,
            theta=np.pi/180,
            threshold=self.config['hough_threshold'],
            minLineLength=self.config['hough_min_line_length'],
            maxLineGap=self.config['hough_max_line_gap']
        )
        
        if lines is None:
            return []
        
        return [line[0] for line in lines]
    
    def analyze_lines(self, lines, image_width, image_height):
        """
        検出されたラインを分析
        
        Args:
            lines: ライン座標のリスト
            image_width: 画像幅
            image_height: 画像高さ
        
        Returns:
            dict: 分析結果
        """
        if not lines:
            return {
                'direction': 'center',
                'curve_entry': 0.0,
                'angle': 0.0,
                'curve_type': 'straight',
                'confidence': 0.0
            }
        
        center_x = image_width / 2
        
        # ラインの中心点と角度を計算
        line_centers = []
        line_angles = []
        
        for x1, y1, x2, y2 in lines:
            # 中心点
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            line_centers.append((cx, cy))
            
            # 角度（水平線からの角度）
            if x2 - x1 != 0:
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            else:
                angle = 90 if y2 > y1 else -90
            line_angles.append(angle)
        
        # 平均中心点
        avg_cx = np.mean([c[0] for c in line_centers])
        
        # 平均角度（垂直に近い角度を優先）
        vertical_angles = [a for a in line_angles if abs(abs(a) - 90) < 45]
        if vertical_angles:
            avg_angle = np.mean(vertical_angles)
        else:
            avg_angle = np.mean(line_angles)
        
        # 方向を判定（中心からのずれ）
        offset = (avg_cx - center_x) / center_x  # -1 ~ 1
        
        if offset < -0.2:
            direction = 'left'
        elif offset > 0.2:
            direction = 'right'
        else:
            direction = 'center'
        
        # カーブ侵入度（中心からの絶対距離）
        curve_entry = min(1.0, abs(offset))
        
        # 角度を正規化（-45 ~ 45度）
        # 90度が真っ直ぐなので、そこからのずれを計算
        if avg_angle > 0:
            normalized_angle = 90 - avg_angle
        else:
            normalized_angle = -90 - avg_angle
        
        normalized_angle = max(-45, min(45, normalized_angle))
        
        # カーブタイプを判定
        angle_variation = np.std(line_angles) if len(line_angles) > 1 else 0
        
        if angle_variation > 20 or abs(normalized_angle) > 25:
            curve_type = 'sharp'
        elif angle_variation > 10 or abs(normalized_angle) > 10:
            curve_type = 'gentle'
        else:
            curve_type = 'straight'
        
        # 信頼度（検出されたラインの数に基づく）
        confidence = min(1.0, len(lines) / 10)
        
        return {
            'direction': direction,
            'curve_entry': round(curve_entry, 3),
            'angle': round(normalized_angle, 1),
            'curve_type': curve_type,
            'confidence': round(confidence, 2)
        }
    
    def analyze_by_regions(self, mask, image_width, image_height):
        """
        画像を領域に分割して分析（ラインが検出できない場合のフォールバック）
        
        Args:
            mask: 二値マスク画像
            image_width: 画像幅
            image_height: 画像高さ
        
        Returns:
            dict: 分析結果
        """
        roi_top = int(image_height * self.config['roi_top_ratio'])
        roi_mask = mask[roi_top:, :]
        
        # 左、中央、右の領域に分割
        third = image_width // 3
        
        left_region = roi_mask[:, :third]
        center_region = roi_mask[:, third:2*third]
        right_region = roi_mask[:, 2*third:]
        
        # 各領域の白ピクセル数
        left_count = np.sum(left_region > 0)
        center_count = np.sum(center_region > 0)
        right_count = np.sum(right_region > 0)
        
        total = left_count + center_count + right_count
        
        if total == 0:
            return {
                'direction': 'center',
                'curve_entry': 0.0,
                'angle': 0.0,
                'curve_type': 'straight',
                'confidence': 0.0
            }
        
        # 重心を計算
        weighted_pos = (left_count * 0 + center_count * 0.5 + right_count * 1) / total
        
        # 方向を判定
        if weighted_pos < 0.35:
            direction = 'left'
        elif weighted_pos > 0.65:
            direction = 'right'
        else:
            direction = 'center'
        
        # カーブ侵入度
        curve_entry = abs(weighted_pos - 0.5) * 2
        
        # 角度を推定（各領域のバランスから）
        angle = (weighted_pos - 0.5) * 90  # -45 ~ 45
        
        # カーブタイプ
        balance = max(left_count, right_count) / (min(left_count, right_count) + 1)
        
        if balance > 5:
            curve_type = 'sharp'
        elif balance > 2:
            curve_type = 'gentle'
        else:
            curve_type = 'straight'
        
        confidence = min(1.0, total / (image_width * (image_height - roi_top) * 0.1))
        
        return {
            'direction': direction,
            'curve_entry': round(curve_entry, 3),
            'angle': round(angle, 1),
            'curve_type': curve_type,
            'confidence': round(confidence, 2)
        }
    
    def process_image(self, image_path):
        """
        単一画像を処理してラベルを生成
        赤い壁の位置から車の位置・向きを推定
        
        Args:
            image_path: 画像ファイルパス
        
        Returns:
            dict: 自動生成されたラベル
        """
        # 画像を読み込み
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # 前処理
        preprocessed = self.preprocess_image(image)
        
        # 赤い壁を検出
        red_mask = self.detect_lines_color(preprocessed)
        
        # ROIを適用
        roi_mask = self.apply_roi(red_mask)
        
        # ハフ変換でライン検出
        lines = self.find_line_segments(roi_mask)
        
        if lines:
            # ラインが検出された場合
            result = self.analyze_red_walls(lines, red_mask, width, height)
        else:
            # ラインが検出されなかった場合、領域ベースの分析
            result = self.analyze_by_regions(red_mask, width, height)
        
        return result
    
    def analyze_red_walls(self, lines, mask, image_width, image_height):
        """
        赤い壁の位置から車の状態を分析
        
        左右の壁の位置バランスから方向を判定：
        - 左壁が多い → 車は右寄り → 左に曲がる必要あり
        - 右壁が多い → 車は左寄り → 右に曲がる必要あり
        
        Args:
            lines: 検出されたライン
            mask: 赤マスク
            image_width: 画像幅
            image_height: 画像高さ
        
        Returns:
            dict: 分析結果
        """
        roi_top = int(image_height * self.config['roi_top_ratio'])
        roi_mask = mask[roi_top:, :]
        
        center_x = image_width / 2
        
        # 左右の壁のピクセル数をカウント
        left_half = roi_mask[:, :image_width//2]
        right_half = roi_mask[:, image_width//2:]
        
        left_wall_count = np.sum(left_half > 0)
        right_wall_count = np.sum(right_half > 0)
        
        total = left_wall_count + right_wall_count
        
        if total == 0:
            return {
                'direction': 'center',
                'curve_entry': 0.0,
                'angle': 0.0,
                'curve_type': 'straight',
                'confidence': 0.0
            }
        
        # 壁の重心位置を計算（X座標）
        # 左壁が多い → 車は右寄り → 左に向かうべき
        # 右壁が多い → 車は左寄り → 右に向かうべき
        wall_balance = (right_wall_count - left_wall_count) / total
        
        # ラインの角度も考慮
        line_angles = []
        for x1, y1, x2, y2 in lines:
            if abs(x2 - x1) > 5:  # ほぼ垂直なラインのみ
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                line_angles.append(angle)
        
        if line_angles:
            # 垂直に近い角度（90度付近）からのずれ
            avg_angle = np.mean(line_angles)
            if avg_angle > 0:
                angle_offset = 90 - avg_angle
            else:
                angle_offset = -90 - avg_angle
        else:
            angle_offset = wall_balance * 30
        
        # 方向を判定
        if wall_balance < -0.15:
            direction = 'left'  # 左壁が多い → 左に寄っている → 右に向かう必要
        elif wall_balance > 0.15:
            direction = 'right'  # 右壁が多い → 右に寄っている → 左に向かう必要
        else:
            direction = 'center'
        
        # 注意：方向は「車がどちらに寄っているか」ではなく
        # 「どちらに向かうべきか」で解釈を変える
        # 左壁が多い → 右に向かうべき → direction = 'right' とするか検討
        
        # カーブ侵入度（壁のバランスの偏り）
        curve_entry = min(1.0, abs(wall_balance))
        
        # 角度
        normalized_angle = max(-45, min(45, angle_offset))
        
        # カーブタイプ
        angle_std = np.std(line_angles) if len(line_angles) > 1 else 0
        
        if abs(wall_balance) > 0.4 or angle_std > 25:
            curve_type = 'sharp'
        elif abs(wall_balance) > 0.2 or angle_std > 15:
            curve_type = 'gentle'
        else:
            curve_type = 'straight'
        
        # 信頼度
        confidence = min(1.0, total / (image_width * (image_height - roi_top) * 0.05))
        
        return {
            'direction': direction,
            'curve_entry': round(curve_entry, 3),
            'angle': round(normalized_angle, 1),
            'curve_type': curve_type,
            'confidence': round(confidence, 2)
        }
    
    def process_directory(self, images_dir, output_file, show_progress=True):
        """
        ディレクトリ内の全画像を処理
        
        Args:
            images_dir: 画像ディレクトリ
            output_file: 出力ラベルファイル
            show_progress: プログレスバーを表示するか
        
        Returns:
            dict: 全ラベル
        """
        image_files = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg")),
            key=lambda x: int(os.path.basename(x).split('_')[0])
        )
        
        print(f"Processing {len(image_files)} images...")
        
        labels = {}
        
        iterator = tqdm(image_files) if show_progress else image_files
        
        for img_path in iterator:
            img_name = os.path.basename(img_path)
            result = self.process_image(img_path)
            
            if result:
                labels[img_name] = result
        
        # 保存
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)
        
        print(f"\nLabels saved to {output_file}")
        print(f"Total labeled: {len(labels)}")
        
        # 統計を表示
        self._print_statistics(labels)
        
        return labels
    
    def _print_statistics(self, labels):
        """統計情報を表示"""
        if not labels:
            return
        
        directions = ['left', 'center', 'right']
        curve_types = ['straight', 'gentle', 'sharp']
        
        dir_counts = {d: sum(1 for l in labels.values() if l['direction'] == d) for d in directions}
        type_counts = {t: sum(1 for l in labels.values() if l['curve_type'] == t) for t in curve_types}
        
        avg_confidence = np.mean([l['confidence'] for l in labels.values()])
        avg_curve_entry = np.mean([l['curve_entry'] for l in labels.values()])
        avg_angle = np.mean([l['angle'] for l in labels.values()])
        
        print(f"\n=== Statistics ===")
        print(f"Direction distribution: {dir_counts}")
        print(f"Curve type distribution: {type_counts}")
        print(f"Average confidence: {avg_confidence:.2%}")
        print(f"Average curve entry: {avg_curve_entry:.2%}")
        print(f"Average angle: {avg_angle:.1f}°")
    
    def visualize_detection(self, image_path, save_path=None):
        """
        検出結果を可視化（赤い壁検出用）
        
        Args:
            image_path: 画像ファイルパス
            save_path: 保存先（Noneの場合は表示のみ）
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read: {image_path}")
            return
        
        height, width = image.shape[:2]
        
        # 処理
        preprocessed = self.preprocess_image(image)
        red_mask = self.detect_lines_color(preprocessed)
        roi_mask = self.apply_roi(red_mask)
        lines = self.find_line_segments(roi_mask)
        
        # ラベル生成
        if lines:
            result = self.analyze_red_walls(lines, red_mask, width, height)
        else:
            result = self.analyze_by_regions(red_mask, width, height)
        
        # 可視化
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 元画像
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        # 赤マスク
        axes[0, 1].imshow(red_mask, cmap='gray')
        axes[0, 1].set_title('Red Wall Mask')
        axes[0, 1].axis('off')
        
        # ROI適用後
        axes[0, 2].imshow(roi_mask, cmap='gray')
        axes[0, 2].set_title('ROI Applied')
        axes[0, 2].axis('off')
        
        # 左右分割表示
        roi_top = int(height * self.config['roi_top_ratio'])
        left_right_vis = np.zeros((height, width, 3), dtype=np.uint8)
        left_right_vis[:, :width//2, 2] = red_mask[:, :width//2]  # 左=赤
        left_right_vis[:, width//2:, 1] = red_mask[:, width//2:]  # 右=緑
        cv2.line(left_right_vis, (width//2, 0), (width//2, height), (255, 255, 0), 2)
        cv2.line(left_right_vis, (0, roi_top), (width, roi_top), (0, 255, 255), 2)
        axes[1, 0].imshow(left_right_vis)
        axes[1, 0].set_title('Left(Red) / Right(Green) Regions')
        axes[1, 0].axis('off')
        
        # ライン検出結果
        line_image = image.copy()
        for x1, y1, x2, y2 in lines:
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 中心線を描画
        cv2.line(line_image, (width//2, 0), (width//2, height), (255, 255, 0), 1)
        axes[1, 1].imshow(cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f'Detected Lines ({len(lines)})')
        axes[1, 1].axis('off')
        
        # 結果
        result_text = f"""
Auto-Generated Labels
=====================

Direction: {result['direction']}
Curve Entry: {result['curve_entry']:.1%}
Angle: {result['angle']:.1f}°
Curve Type: {result['curve_type']}
Confidence: {result['confidence']:.1%}
"""
        axes[1, 2].text(0.1, 0.5, result_text, transform=axes[1, 2].transAxes,
                       fontsize=12, verticalalignment='center', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 2].axis('off')
        axes[1, 2].set_title('Auto-Generated Labels')
        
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
    
    parser = argparse.ArgumentParser(description='Auto-label images using image processing')
    parser.add_argument('--images_dir', type=str, default='images',
                        help='Path to images directory')
    parser.add_argument('--output', type=str, default='labels_auto.json',
                        help='Output labels file')
    parser.add_argument('--visualize', type=str, default=None,
                        help='Visualize a specific image')
    parser.add_argument('--sample_vis', type=int, default=0,
                        help='Visualize N random samples')
    
    args = parser.parse_args()
    
    labeler = AutoLabeler()
    
    if args.visualize:
        labeler.visualize_detection(args.visualize, 'auto_label_debug.png')
    elif args.sample_vis > 0:
        # ランダムサンプルを可視化
        import random
        image_files = glob.glob(os.path.join(args.images_dir, "*.jpg"))
        samples = random.sample(image_files, min(args.sample_vis, len(image_files)))
        
        os.makedirs('auto_label_samples', exist_ok=True)
        for i, img_path in enumerate(samples):
            save_path = f'auto_label_samples/sample_{i+1}.png'
            labeler.visualize_detection(img_path, save_path)
    else:
        labeler.process_directory(args.images_dir, args.output)


if __name__ == "__main__":
    main()
