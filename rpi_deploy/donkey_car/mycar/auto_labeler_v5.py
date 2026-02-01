"""
自動ラベリングシステム v5
改善版 - 地面ベースの進路検出

コンセプト:
1. ROIで下部70%に限定
2. 赤（壁）と黒（地面）を検出
3. 画面中央最下部から繋がっている黒い部分のみを抽出
4. 壁で隔てられた場所は無視
5. 大きい道を主として検知、脇道があれば追加
6. 道の中央を検知して方向を判定
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path


MAX_PATHS = 3
CURVE_DIRECTIONS = ['left', 'straight', 'right']
CURVE_STAGES = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']


class AutoLabelerV5:
    """
    地面ベースの進路検出システム
    """
    
    def __init__(self, config=None):
        self.config = config or self._default_config()
    
    def _default_config(self):
        return {
            # 赤い壁の色範囲（HSV）
            'red_lower1': np.array([0, 70, 50]),
            'red_upper1': np.array([15, 255, 255]),
            'red_lower2': np.array([155, 70, 50]),
            'red_upper2': np.array([180, 255, 255]),
            
            # 黒い地面の色範囲（HSV）
            'ground_lower': np.array([0, 0, 0]),
            'ground_upper': np.array([180, 255, 80]),  # 暗い部分全般
            
            # ROI設定 - 画像の上部30%をカット
            'roi_top_ratio': 0.30,
            
            # 進路検出パラメータ
            'min_path_area': 500,      # 最小進路面積
            'min_branch_area': 200,    # 最小脇道面積
            'direction_threshold': 1.5, # 方向判定の傾き閾値
            
            # 分析用の行数
            'analysis_rows': 10,
        }
    
    def detect_red_walls(self, image):
        """赤い壁を検出"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 赤の2つの範囲でマスク
        red_mask1 = cv2.inRange(hsv, self.config['red_lower1'], self.config['red_upper1'])
        red_mask2 = cv2.inRange(hsv, self.config['red_lower2'], self.config['red_upper2'])
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # モルフォロジー処理
        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        
        return red_mask
    
    def detect_ground(self, image, red_mask):
        """
        地面（黒い部分）を検出
        壁でない暗い部分を地面とする
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 暗い部分を検出
        dark_mask = cv2.inRange(hsv, self.config['ground_lower'], self.config['ground_upper'])
        
        # 壁を除外
        ground_mask = cv2.bitwise_and(dark_mask, cv2.bitwise_not(red_mask))
        
        # モルフォロジー処理（穴埋め・ノイズ除去）
        kernel = np.ones((5, 5), np.uint8)
        ground_mask = cv2.morphologyEx(ground_mask, cv2.MORPH_CLOSE, kernel)
        ground_mask = cv2.morphologyEx(ground_mask, cv2.MORPH_OPEN, kernel)
        
        return ground_mask
    
    def apply_roi(self, mask, height):
        """ROIを適用（上部30%をマスク）"""
        roi_top = int(height * self.config['roi_top_ratio'])
        roi_mask = mask.copy()
        roi_mask[:roi_top, :] = 0
        return roi_mask, roi_top
    
    def flood_fill_from_bottom_center(self, ground_mask, width, height):
        """
        画面中央最下部から繋がっている地面を抽出
        
        Returns:
            connected_mask: 繋がっている地面のマスク
        """
        # シード点（中央最下部）
        seed_x = width // 2
        seed_y = height - 1
        
        # シード点が地面でない場合、近くの地面を探す
        if ground_mask[seed_y, seed_x] == 0:
            # 最下行で地面を探す
            for dx in range(width // 2):
                if seed_x + dx < width and ground_mask[seed_y, seed_x + dx] > 0:
                    seed_x = seed_x + dx
                    break
                if seed_x - dx >= 0 and ground_mask[seed_y, seed_x - dx] > 0:
                    seed_x = seed_x - dx
                    break
        
        # flood fill用のマスク（元のマスクより2ピクセル大きい）
        h, w = ground_mask.shape
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        
        # 入力マスクをコピー（flood fillは入力を変更するため）
        temp_mask = ground_mask.copy()
        
        # flood fill実行
        if ground_mask[seed_y, seed_x] > 0:
            cv2.floodFill(temp_mask, flood_mask, (seed_x, seed_y), 128)
        
        # 塗りつぶされた部分（値が128）を抽出
        connected_mask = np.where(temp_mask == 128, 255, 0).astype(np.uint8)
        
        return connected_mask
    
    def find_path_regions(self, connected_mask, ground_mask, width, height, roi_top):
        """
        メイン進路と脇道を検出
        
        Returns:
            paths: 検出された進路のリスト
        """
        paths = []
        
        # メイン進路（繋がっている地面）
        main_area = np.sum(connected_mask > 0)
        if main_area >= self.config['min_path_area']:
            paths.append({
                'mask': connected_mask,
                'area': main_area,
                'is_main': True
            })
        
        # 脇道を探す（繋がっていない地面領域）
        remaining_ground = cv2.bitwise_and(ground_mask, cv2.bitwise_not(connected_mask))
        
        # 連結成分分析で別の進路を検出
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(remaining_ground)
        
        for i in range(1, num_labels):  # 0は背景
            area = stats[i, cv2.CC_STAT_AREA]
            
            if area >= self.config['min_branch_area']:
                # この領域がメイン進路の近くにあるか確認
                branch_mask = (labels == i).astype(np.uint8) * 255
                
                # 中央付近にあり、下部まで到達している場合は脇道として追加
                centroid_x = centroids[i][0]
                bottom_y = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
                
                # 画面の中央1/3以内で、下半分に存在する場合
                if (width * 0.2 < centroid_x < width * 0.8 and 
                    bottom_y > (roi_top + height) / 2):
                    paths.append({
                        'mask': branch_mask,
                        'area': area,
                        'is_main': False
                    })
        
        # 面積順にソート（大きい順）
        paths.sort(key=lambda x: x['area'], reverse=True)
        
        return paths[:MAX_PATHS]  # 最大3進路
    
    def analyze_path(self, path_mask, width, height, roi_top):
        """
        進路の形状を分析して進行方向・角度を計算
        
        進行方向の定義:
        - 道の先（奥・画面上部）が車両の現在位置（画面下部）より右にある → right
        - 道の先（奥・画面上部）が車両の現在位置（画面下部）より左にある → left
        - ほぼ中央 → straight
        
        Returns:
            dict: 進路の情報
        """
        # 分析する行（下から上へ: 近→遠）
        rows = np.linspace(height - 5, roi_top + 5, self.config['analysis_rows']).astype(int)
        
        centers = []
        widths = []
        
        for row_idx in rows:
            row = path_mask[row_idx, :]
            
            # この行での進路のピクセルを取得
            path_pixels = np.where(row > 0)[0]
            
            if len(path_pixels) > 0:
                left = path_pixels[0]
                right = path_pixels[-1]
                center = (left + right) / 2
                path_width = right - left
                
                centers.append(center)
                widths.append(path_width)
            else:
                # 進路がない行は前の値を使用
                if centers:
                    centers.append(centers[-1])
                    widths.append(widths[-1] if widths else 0)
                else:
                    centers.append(width / 2)
                    widths.append(0)
        
        centers = np.array(centers)
        widths = np.array(widths)
        
        # 進行方向を判定: 道の先端（奥）が現在位置からどちらにあるか
        # centers[0] = 車両の現在位置（画面下部）
        # centers[-1] = 道の先端（画面上部・奥）
        if len(centers) >= 2:
            # 道の先端と現在位置の差
            forward_offset = centers[-1] - centers[0]  # 正=右にある, 負=左にある
            
            # 傾きも計算（デバッグ用）
            center_slope = np.polyfit(range(len(centers)), centers, 1)[0]
        else:
            forward_offset = 0
            center_slope = 0
        
        # 角度を計算（道の曲がり具合）
        vertical_dist = abs(rows[0] - rows[-1]) if len(rows) > 1 else 1
        horizontal_dist = centers[-1] - centers[0] if len(centers) > 1 else 0
        
        angle_rad = np.arctan2(abs(horizontal_dist), vertical_dist)
        angle = abs(np.degrees(angle_rad))
        angle = min(120, angle)
        
        # 進行方向を判定（道の先がどちらにあるか）
        # 閾値はピクセル数で判定（画面幅の10%程度）
        offset_threshold = width * 0.08
        
        if forward_offset > offset_threshold:
            direction = 'right'
        elif forward_offset < -offset_threshold:
            direction = 'left'
        else:
            direction = 'straight'
        
        # 進路の平均中心と幅
        avg_center = np.mean(centers)
        avg_width = np.mean(widths[widths > 0]) if np.any(widths > 0) else 0
        
        # 段階を判定
        stage = self._determine_stage(centers, widths, width, direction, angle)
        
        # 距離を推定
        distance = self._estimate_distance(centers, widths, stage)
        
        return {
            'direction': direction,
            'angle': float(angle),
            'stage': stage,
            'distance': float(distance),
            'valid': True,
            'center': float(avg_center),
            'width': float(avg_width),
            'debug': {
                'forward_offset': float(forward_offset),
                'center_slope': float(center_slope),
                'offset_threshold': float(offset_threshold),
                'centers': centers.tolist(),
                'widths': widths.tolist()
            }
        }
    
    def _determine_stage(self, centers, widths, width, direction, angle):
        """カーブの段階を判定"""
        if angle < 5:
            return 'not_curve'
        
        # 幅の変化を確認
        if len(widths) >= 2 and np.any(widths > 0):
            valid_widths = widths[widths > 0]
            if len(valid_widths) >= 2:
                width_ratio = valid_widths[-1] / valid_widths[0] if valid_widths[0] > 0 else 1
            else:
                width_ratio = 1
        else:
            width_ratio = 1
        
        # 中心のオフセット
        center_x = width / 2
        offset = abs(np.mean(centers) - center_x) / center_x if len(centers) > 0 else 0
        
        if width_ratio < 0.7:
            # 奥が狭くなる = カーブに入っていく
            return 'entering' if offset > 0.1 else 'before'
        elif width_ratio > 1.3:
            # 奥が広がる = カーブから出ていく
            return 'exiting' if offset > 0.1 else 'after'
        else:
            # 幅があまり変わらない
            return 'middle' if offset > 0.2 else 'not_curve'
    
    def _estimate_distance(self, centers, widths, stage):
        """カーブまでの距離を推定"""
        if stage == 'not_curve':
            return 1.0
        elif stage in ['middle', 'entering', 'exiting']:
            return -1.0  # カーブ中
        elif stage == 'before':
            # 幅の変化から距離を推定
            if len(widths) >= 2 and np.any(widths > 0):
                valid_widths = widths[widths > 0]
                if len(valid_widths) >= 2:
                    ratio = valid_widths[-1] / valid_widths[0] if valid_widths[0] > 0 else 1
                    return max(0.1, min(1.0, ratio))
            return 0.5
        else:  # after
            return 1.0
    
    def analyze_image(self, image_path):
        """画像を分析してラベルを生成"""
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # 1. 赤い壁を検出
        red_mask = self.detect_red_walls(image)
        
        # 2. 地面を検出
        ground_mask = self.detect_ground(image, red_mask)
        
        # 3. ROIを適用
        ground_roi, roi_top = self.apply_roi(ground_mask, height)
        red_roi, _ = self.apply_roi(red_mask, height)
        
        # 4. 中央最下部から繋がっている地面を抽出
        connected_mask = self.flood_fill_from_bottom_center(ground_roi, width, height)
        
        # 5. 進路領域を検出（メイン + 脇道）
        path_regions = self.find_path_regions(connected_mask, ground_roi, width, height, roi_top)
        
        # 6. 各進路を分析
        path_infos = []
        
        for region in path_regions:
            path_info = self.analyze_path(region['mask'], width, height, roi_top)
            path_info['is_main'] = region['is_main']
            path_info['area'] = int(region['area'])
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
        
        # 信頼度（繋がっている地面の割合）
        roi_area = (height - roi_top) * width
        connected_area = np.sum(connected_mask > 0)
        confidence = float(min(1.0, connected_area / (roi_area * 0.5)))
        
        return {
            'num_paths': len([p for p in path_infos if p.get('valid', False)]),
            'paths': path_infos,
            'confidence': confidence,
        }
    
    def process_image(self, image_path):
        """analyze_imageのエイリアス（互換性のため）"""
        return self.analyze_image(image_path)
    
    def get_debug_visualization(self, image_path):
        """デバッグ用の可視化画像を生成"""
        image = cv2.imread(str(image_path))
        if image is None:
            return None, None, None, None
        
        height, width = image.shape[:2]
        
        # 1. 壁と地面の検出
        red_mask = self.detect_red_walls(image)
        ground_mask = self.detect_ground(image, red_mask)
        
        # 2. ROI適用
        ground_roi, roi_top = self.apply_roi(ground_mask, height)
        
        # 3. 繋がっている地面
        connected_mask = self.flood_fill_from_bottom_center(ground_roi, width, height)
        
        # 4. 進路検出
        path_regions = self.find_path_regions(connected_mask, ground_roi, width, height, roi_top)
        
        # 可視化画像を作成
        # a. オリジナル
        vis_original = image.copy()
        
        # b. 壁と地面
        vis_walls_ground = image.copy()
        vis_walls_ground[red_mask > 0] = [0, 0, 255]  # 壁を赤
        vis_walls_ground[ground_mask > 0] = [50, 50, 50]  # 地面を暗く
        
        # c. 繋がっている地面
        vis_connected = image.copy()
        vis_connected[:roi_top, :] = vis_connected[:roi_top, :] // 3  # ROI外を暗く
        vis_connected[connected_mask > 0] = [0, 255, 0]  # 繋がっている地面を緑
        cv2.line(vis_connected, (0, roi_top), (width, roi_top), (255, 255, 0), 2)
        
        # d. 分析結果
        vis_analysis = image.copy()
        colors = [(0, 255, 0), (255, 255, 0), (255, 0, 255)]  # 緑、黄、マゼンタ
        
        for i, region in enumerate(path_regions):
            color = colors[i % len(colors)]
            vis_analysis[region['mask'] > 0] = color
            
            # 中心線を描画
            path_info = self.analyze_path(region['mask'], width, height, roi_top)
            if 'debug' in path_info and 'centers' in path_info['debug']:
                centers = path_info['debug']['centers']
                rows = np.linspace(roi_top + 5, height - 5, len(centers)).astype(int)
                
                for j in range(len(centers) - 1):
                    pt1 = (int(centers[j]), int(rows[j]))
                    pt2 = (int(centers[j+1]), int(rows[j+1]))
                    cv2.line(vis_analysis, pt1, pt2, (255, 255, 255), 2)
        
        cv2.line(vis_analysis, (0, roi_top), (width, roi_top), (255, 255, 0), 2)
        
        return vis_original, vis_walls_ground, vis_connected, vis_analysis


def main():
    """テスト実行"""
    import argparse
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description="Auto Labeler V5")
    parser.add_argument('--images_dir', type=str, default='images', help='画像ディレクトリ')
    parser.add_argument('--output', type=str, default='labels_v5.json', help='出力ファイル')
    
    args = parser.parse_args()
    
    labeler = AutoLabelerV5()
    
    # 画像を処理
    image_files = list(Path(args.images_dir).glob("*.jpg"))
    print(f"Found {len(image_files)} images")
    
    results = {}
    for image_path in tqdm(image_files, desc="Processing"):
        result = labeler.analyze_image(str(image_path))
        if result:
            results[image_path.name] = result
    
    # 結果を保存
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
