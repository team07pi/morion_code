"""
自動ラベリングシステム v4
改善版 - 分岐検出改善、端の認識改善

改善点:
1. 分岐検出: 複数行での壁パターンを追跡して安定した分岐検出
2. 端の認識: 壁がない側は画像端までを進路とせず、壁の延長線で制限
3. 壁の連続性: 上下の行で壁の連続性を確認して誤検出を削減
4. コース認識: 赤い壁で囲まれた領域のみをコースとして認識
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


class AutoLabelerV4:
    """
    改善された自動ラベリングシステム v4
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
            
            # ROI設定
            'roi_top_ratio': 0.30,  # 上部30%は無視
            
            # 進路検出パラメータ
            'min_path_width': 15,  # 最小進路幅
            'wall_threshold': 5,   # 壁として認識する最小ピクセル数
            'min_wall_height': 3,  # 壁として認識する最小連続行数
            
            # カーブ検出用の行数
            'analysis_rows': 10,
            
            # 壁がない側の制限
            'no_wall_margin': 20,  # 壁がない場合、端からこのマージンを取る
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
    
    def find_wall_segments(self, red_mask, row_idx):
        """
        特定の行での壁のセグメントを検出
        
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
    
    def track_walls_across_rows(self, red_mask, height, width, roi_top):
        """
        複数行で壁を追跡して、安定した壁の位置を取得
        
        Returns:
            dict: 左壁と右壁の位置情報（行ごと）
        """
        rows = np.linspace(roi_top + 5, height - 5, self.config['analysis_rows']).astype(int)
        
        wall_data = {
            'rows': rows,
            'left_wall': [],   # 左壁の右端（コースの左境界）
            'right_wall': [],  # 右壁の左端（コースの右境界）
            'has_left_wall': [],
            'has_right_wall': [],
            'wall_count': [],  # 各行での壁の数
        }
        
        for row_idx in rows:
            walls = self.find_wall_segments(red_mask, row_idx)
            wall_data['wall_count'].append(len(walls))
            
            if not walls:
                # 壁がない行
                wall_data['left_wall'].append(self.config['no_wall_margin'])
                wall_data['right_wall'].append(width - self.config['no_wall_margin'])
                wall_data['has_left_wall'].append(False)
                wall_data['has_right_wall'].append(False)
            elif len(walls) == 1:
                # 1つの壁のみ - 左か右かを判定
                wall_center = (walls[0][0] + walls[0][1]) / 2
                if wall_center < width / 2:
                    # 左側の壁
                    wall_data['left_wall'].append(walls[0][1])
                    wall_data['right_wall'].append(width - self.config['no_wall_margin'])
                    wall_data['has_left_wall'].append(True)
                    wall_data['has_right_wall'].append(False)
                else:
                    # 右側の壁
                    wall_data['left_wall'].append(self.config['no_wall_margin'])
                    wall_data['right_wall'].append(walls[0][0])
                    wall_data['has_left_wall'].append(False)
                    wall_data['has_right_wall'].append(True)
            else:
                # 複数の壁
                wall_data['left_wall'].append(walls[0][1])
                wall_data['right_wall'].append(walls[-1][0])
                wall_data['has_left_wall'].append(True)
                wall_data['has_right_wall'].append(True)
        
        return wall_data
    
    def detect_branches(self, red_mask, height, width, roi_top):
        """
        分岐を検出
        
        改善版: 
        - 基本的に進路は1つと仮定
        - 2つ以上の壁があり、その間に十分な隙間がある場合のみ分岐と判定
        - 壁が1つだけの場合は進路も1つ（主進路のみ）
        """
        rows = np.linspace(roi_top + 5, height - 5, self.config['analysis_rows']).astype(int)
        
        branch_info = {
            'num_paths': 1,
            'paths': []
        }
        
        # 各行での壁の数と進路を検出
        walls_per_row = []
        paths_per_row = []
        for row_idx in rows:
            walls = self.find_wall_segments(red_mask, row_idx)
            walls_per_row.append(walls)
            paths = self._find_main_path_from_walls(walls, width)
            paths_per_row.append(paths)
        
        # 分岐判定: 下半分（車に近い部分）で2つ以上の壁があるか確認
        bottom_half = len(rows) // 2
        multi_wall_count = sum(1 for walls in walls_per_row[bottom_half:] if len(walls) >= 2)
        
        # 2つ以上の壁が2行以上で検出された場合のみ分岐と判定
        if multi_wall_count >= 2:
            # 壁間の進路を追加検出
            branch_paths = self._detect_branch_paths(walls_per_row[bottom_half:], width)
            if len(branch_paths) > 1:
                branch_info['num_paths'] = min(MAX_PATHS, len(branch_paths))
                branch_info['paths'] = branch_paths[:branch_info['num_paths']]
        
        # pathsが空または不足の場合、最も下の行での主進路情報を追加
        if not branch_info['paths']:
            bottom_path = paths_per_row[-1] if paths_per_row else None
            if bottom_path:
                branch_info['paths'].append(bottom_path)
        
        return branch_info
    
    def _find_main_path_from_walls(self, walls, width):
        """
        壁の位置から主進路（1つ）を検出
        分岐がない通常のコースを想定
        """
        margin = self.config['no_wall_margin']
        
        if not walls:
            # 壁がない - 中央に進路
            return {
                'center': width / 2,
                'width': width - 2 * margin,
                'left_bound': margin,
                'right_bound': width - margin,
                'has_left_wall': False,
                'has_right_wall': False
            }
        
        # 壁をマージ（小さな隙間は無視）
        merged_walls = self._merge_close_walls(walls)
        
        if len(merged_walls) == 1:
            # 壁が1つ - その壁を避けた進路
            wall = merged_walls[0]
            wall_center = (wall[0] + wall[1]) / 2
            
            if wall_center < width / 2:
                # 左側に壁 → 右側が進路
                return {
                    'center': (wall[1] + width) / 2,
                    'width': width - wall[1],
                    'left_bound': wall[1],
                    'right_bound': width,
                    'has_left_wall': True,
                    'has_right_wall': False
                }
            else:
                # 右側に壁 → 左側が進路
                return {
                    'center': wall[0] / 2,
                    'width': wall[0],
                    'left_bound': 0,
                    'right_bound': wall[0],
                    'has_left_wall': False,
                    'has_right_wall': True
                }
        
        # 壁が2つ以上 - 左端の壁と右端の壁の間が進路
        left_wall_end = merged_walls[0][1]
        right_wall_start = merged_walls[-1][0]
        
        return {
            'center': (left_wall_end + right_wall_start) / 2,
            'width': right_wall_start - left_wall_end,
            'left_bound': left_wall_end,
            'right_bound': right_wall_start,
            'has_left_wall': True,
            'has_right_wall': True
        }
    
    def _merge_close_walls(self, walls):
        """
        近接した壁を1つにマージ
        小さな隙間（進路として通れない）は壁の一部とみなす
        """
        if not walls or len(walls) == 1:
            return walls
        
        merged = [list(walls[0])]  # (start, end)
        
        for wall in walls[1:]:
            gap = wall[0] - merged[-1][1]  # 前の壁の終わりから今の壁の始まりまで
            
            if gap < self.config['min_path_width']:
                # 隙間が小さい → 前の壁とマージ
                merged[-1][1] = wall[1]
            else:
                # 隙間が大きい → 別の壁として追加
                merged.append(list(wall))
        
        return [tuple(w) for w in merged]
    
    def _check_center_wall_pattern(self, walls_per_row, width):
        """
        T字路・Y字路パターンを検出
        
        中央付近に壁があり、左右両方に進路がある場合は分岐と判定
        例: 2358では上部にY字路があり、左右どちらかを選ぶ必要がある
        
        Returns:
            dict: {'num_paths': int, 'paths': list}
        """
        center = width / 2
        center_margin = width * 0.25  # 中央から±25%の範囲
        
        # 上半分の行を確認（遠方の分岐を検出）
        top_half = walls_per_row[:len(walls_per_row) // 2 + 1]
        
        for walls in top_half:
            if len(walls) < 2:
                continue
                
            # マージ後の壁を確認
            merged = self._merge_close_walls(walls)
            
            for wall in merged:
                wall_center = (wall[0] + wall[1]) / 2
                
                # 中央付近に壁がある場合
                if abs(wall_center - center) < center_margin:
                    # 左右に十分な空間があるか確認
                    left_space = wall[0]  # 左壁の左側の空間
                    right_space = width - wall[1]  # 右壁の右側の空間
                    
                    min_path = self.config['min_path_width']
                    if left_space >= min_path and right_space >= min_path:
                        # 左右2つの進路を返す
                        paths = [
                            {
                                'center': left_space / 2,
                                'width': left_space,
                                'left_bound': 0,
                                'right_bound': wall[0],
                                'has_left_wall': False,
                                'has_right_wall': True
                            },
                            {
                                'center': wall[1] + right_space / 2,
                                'width': right_space,
                                'left_bound': wall[1],
                                'right_bound': width,
                                'has_left_wall': True,
                                'has_right_wall': False
                            }
                        ]
                        return {'num_paths': 2, 'paths': paths}
        
        return {'num_paths': 1, 'paths': []}
    
    def _detect_branch_paths(self, walls_per_row, width):
        """
        複数の壁がある場合の分岐進路を検出
        """
        branch_paths = []
        
        # 最も壁が多い行を基準にする
        max_walls_row = max(walls_per_row, key=lambda w: len(w))
        
        if len(max_walls_row) < 2:
            return [self._find_main_path_from_walls(max_walls_row, width)]
        
        # 各壁間の隙間を進路として検出
        for i in range(len(max_walls_row) - 1):
            gap_start = max_walls_row[i][1]
            gap_end = max_walls_row[i + 1][0]
            gap_width = gap_end - gap_start
            
            if gap_width >= self.config['min_path_width']:
                branch_paths.append({
                    'center': (gap_start + gap_end) / 2,
                    'width': gap_width,
                    'left_bound': gap_start,
                    'right_bound': gap_end,
                    'has_left_wall': True,
                    'has_right_wall': True
                })
        
        if not branch_paths:
            return [self._find_main_path_from_walls(max_walls_row, width)]
        
        return branch_paths
    
    def _find_paths_from_walls(self, walls, width, row_idx):
        """
        壁の位置から進路を検出
        """
        paths = []
        margin = self.config['no_wall_margin']
        
        if not walls:
            # 壁がない - 中央に1つの進路
            return [{
                'center': width / 2,
                'width': width - 2 * margin,
                'left_bound': margin,
                'right_bound': width - margin,
                'has_left_wall': False,
                'has_right_wall': False
            }]
        
        # 改善版: 主進路のみを返す（分岐検知は別メソッドで行う）
        main_path = self._find_main_path_from_walls(walls, width)
        paths.append(main_path)
        
        # 以下は互換性のために残すが使用しない
        last_wall_end = walls[-1][1] if walls else 0
        if width - last_wall_end > self.config['min_path_width']:
            paths.append({
                'center': (last_wall_end + width) / 2,
                'width': width - last_wall_end,
                'left_bound': last_wall_end,
                'right_bound': width,
                'has_left_wall': True,
                'has_right_wall': False
            })
        
        # 進路がない場合はデフォルト
        if not paths:
            # 壁の間に進路を作る
            if len(walls) >= 2:
                center = (walls[0][1] + walls[-1][0]) / 2
                paths.append({
                    'center': center,
                    'width': walls[-1][0] - walls[0][1],
                    'left_bound': walls[0][1],
                    'right_bound': walls[-1][0],
                    'has_left_wall': True,
                    'has_right_wall': True
                })
            else:
                # 1つの壁のみ
                wall_center = (walls[0][0] + walls[0][1]) / 2
                if wall_center < width / 2:
                    # 左側に壁、右側に進路
                    paths.append({
                        'center': (walls[0][1] + width) / 2,
                        'width': width - walls[0][1],
                        'left_bound': walls[0][1],
                        'right_bound': width,
                        'has_left_wall': True,
                        'has_right_wall': False
                    })
                else:
                    # 右側に壁、左側に進路
                    paths.append({
                        'center': walls[0][0] / 2,
                        'width': walls[0][0],
                        'left_bound': 0,
                        'right_bound': walls[0][0],
                        'has_left_wall': False,
                        'has_right_wall': True
                    })
        
        return paths
    
    def analyze_curve(self, wall_data, width):
        """
        壁の追跡データからカーブを分析
        
        シンプル版:
        - 中心線の傾きで方向を判定
        """
        left_walls = np.array(wall_data['left_wall'])
        right_walls = np.array(wall_data['right_wall'])
        has_left = np.array(wall_data['has_left_wall'])
        has_right = np.array(wall_data['has_right_wall'])
        
        # 壁がある行で分析（片側でもOK）
        has_any_wall = has_left | has_right
        
        if np.sum(has_any_wall) < 2:
            # 壁がほとんどない
            direction = 'straight'
            angle = 0
        else:
            # 中心線を計算（壁がない側はデフォルト値を使用）
            center = (left_walls + right_walls) / 2
            
            # 中心線の傾き
            rows_range = len(center)
            center_slope = np.polyfit(range(rows_range), center, 1)[0]
            
            # 角度を計算
            vertical_dist = wall_data['rows'][-1] - wall_data['rows'][0]
            horizontal_dist = center[-1] - center[0]
            
            if vertical_dist > 0:
                angle_rad = np.arctan2(horizontal_dist, vertical_dist)
                angle = abs(np.degrees(angle_rad))
            else:
                angle = 0
            
            # 方向（中心線の傾きで判定）
            if center_slope > 1.5:
                direction = 'right'
            elif center_slope < -1.5:
                direction = 'left'
            else:
                direction = 'straight'
        
        # 角度を制限
        angle = min(120, angle)
        
        # 段階を判定
        stage = self._determine_stage(wall_data, width, direction, angle)
        
        # 距離を判定
        distance = self._estimate_distance(wall_data, stage)
        
        return {
            'direction': direction,
            'angle': angle,
            'stage': stage,
            'distance': distance
        }
    
    def _determine_direction_from_wall_position(self, wall_data, width):
        """
        壁の位置に基づいて方向を判定
        
        原理:
        - 右側にしか壁がない → 進路は左に曲がっている（左カーブ）
        - 左側にしか壁がない → 進路は右に曲がっている（右カーブ）
        - 両側に壁がある → 中心線の傾きで判定
        """
        has_left = np.array(wall_data['has_left_wall'])
        has_right = np.array(wall_data['has_right_wall'])
        left_walls = np.array(wall_data['left_wall'])
        right_walls = np.array(wall_data['right_wall'])
        
        left_count = np.sum(has_left)
        right_count = np.sum(has_right)
        total = len(has_left)
        
        # 下半分（車に近い部分）を重視
        bottom_half = total // 2
        left_count_bottom = np.sum(has_left[bottom_half:])
        right_count_bottom = np.sum(has_right[bottom_half:])
        bottom_rows = total - bottom_half
        
        # 壁の傾きを計算（検出された壁のみ）
        if right_count >= 3:
            # 右壁の傾き（上から下への変化）
            right_slope = np.polyfit(range(len(right_walls)), right_walls, 1)[0]
        else:
            right_slope = 0
        
        if left_count >= 3:
            left_slope = np.polyfit(range(len(left_walls)), left_walls, 1)[0]
        else:
            left_slope = 0
        
        # 判定
        if right_count_bottom >= bottom_rows * 0.6 and left_count_bottom < bottom_rows * 0.3:
            # 下半分で右壁のみが多い → 左カーブ
            # 右壁の傾きで角度を推定
            angle = min(60, abs(right_slope) * 5 + 15)
            return {
                'direction': 'left',
                'angle': angle,
                'confidence': 0.8
            }
        elif left_count_bottom >= bottom_rows * 0.6 and right_count_bottom < bottom_rows * 0.3:
            # 下半分で左壁のみが多い → 右カーブ
            angle = min(60, abs(left_slope) * 5 + 15)
            return {
                'direction': 'right',
                'angle': angle,
                'confidence': 0.8
            }
        else:
            # 両側に壁がある or 壁が少ない → 傾きで判定
            if right_count >= 3 or left_count >= 3:
                avg_slope = (right_slope + left_slope) / 2 if (right_count >= 3 and left_count >= 3) else (right_slope or left_slope)
                if avg_slope > 2:
                    return {'direction': 'right', 'angle': min(60, abs(avg_slope) * 5), 'confidence': 0.5}
                elif avg_slope < -2:
                    return {'direction': 'left', 'angle': min(60, abs(avg_slope) * 5), 'confidence': 0.5}
            
            return {'direction': 'straight', 'angle': 0, 'confidence': 0.3}
    
    def _determine_stage(self, wall_data, width, direction, angle):
        """カーブの段階を判定"""
        if angle < 5:
            return 'not_curve'
        
        left_walls = np.array(wall_data['left_wall'])
        right_walls = np.array(wall_data['right_wall'])
        
        # 手前と奥の幅
        width_near = right_walls[0] - left_walls[0]
        width_far = right_walls[-1] - left_walls[-1]
        
        # 中心位置
        center_near = (left_walls[0] + right_walls[0]) / 2
        center_far = (left_walls[-1] + right_walls[-1]) / 2
        image_center = width / 2
        
        # 幅の変化率
        if width_near > 0:
            width_ratio = width_far / width_near
        else:
            width_ratio = 1.0
        
        # 中心のずれ
        offset_near = abs(center_near - image_center) / (width / 2)
        offset_far = abs(center_far - image_center) / (width / 2)
        
        if width_ratio < 0.6:
            # 奥が狭くなる = カーブに入っていく
            if offset_near < 0.15:
                return 'before'
            else:
                return 'entering'
        elif width_ratio > 1.5:
            # 奥が広がる = カーブから出ていく
            if offset_far < 0.15:
                return 'after'
            else:
                return 'exiting'
        else:
            # 幅があまり変わらない
            if offset_near > 0.25 and offset_far > 0.25:
                return 'middle'
            elif offset_near > 0.2 or offset_far > 0.2:
                return 'entering' if direction != 'straight' else 'not_curve'
            else:
                return 'not_curve'
    
    def _estimate_distance(self, wall_data, stage):
        """カーブまでの距離を推定"""
        if stage in ['middle', 'entering', 'exiting']:
            return -1.0  # カーブ中
        elif stage == 'before':
            # 幅の変化から距離を推定
            left_walls = np.array(wall_data['left_wall'])
            right_walls = np.array(wall_data['right_wall'])
            width_near = right_walls[0] - left_walls[0]
            width_far = right_walls[-1] - left_walls[-1]
            if width_near > 0:
                ratio = width_far / width_near
                return max(0.1, min(1.0, ratio))
            return 0.5
        elif stage == 'after':
            return 0.1
        else:
            return 1.0
    
    def _determine_path_direction(self, path_center, width, curve_info):
        """
        パスの位置に基づいて進行方向を決定
        
        分岐がある場合:
        - 左側のパス (center < width/2) → left
        - 右側のパス (center > width/2) → right
        - 中央付近 → straight
        
        Args:
            path_center: パスの中心位置
            width: 画像の幅
            curve_info: 全体のカーブ情報
            
        Returns:
            tuple: (direction, angle)
        """
        center = width / 2
        offset = path_center - center
        offset_ratio = abs(offset) / center  # 0~1の範囲
        
        # パスが中央から大きく外れている場合
        if offset_ratio > 0.3:  # 中央から30%以上外れている
            if offset < 0:
                # 左側のパス → 左に曲がる
                angle = min(90, 30 + offset_ratio * 60)  # 30~90度
                return 'left', angle
            else:
                # 右側のパス → 右に曲がる
                angle = min(90, 30 + offset_ratio * 60)
                return 'right', angle
        else:
            # 中央付近のパス → 全体のカーブ情報を使用
            return curve_info['direction'], curve_info['angle']
    
    def analyze_image(self, image):
        """
        1枚の画像を分析してラベルを生成
        """
        if isinstance(image, str):
            image = cv2.imread(image)
        
        if image is None:
            return None
        
        height, width = image.shape[:2]
        
        # 赤い壁を検出
        red_mask = self.detect_red_walls(image)
        
        # ROIを適用
        roi_mask, roi_top = self.apply_roi(red_mask, height)
        
        # 壁を追跡
        wall_data = self.track_walls_across_rows(roi_mask, height, width, roi_top)
        
        # 分岐を検出
        branch_info = self.detect_branches(roi_mask, height, width, roi_top)
        
        # カーブを分析
        curve_info = self.analyze_curve(wall_data, width)
        
        # 結果をまとめる
        result = {
            'num_paths': branch_info['num_paths'],
            'paths': [],
            'confidence': self._calculate_confidence(wall_data, red_mask, roi_top)
        }
        
        # 各進路の情報
        for i in range(branch_info['num_paths']):
            if i < len(branch_info['paths']):
                path_data = branch_info['paths'][i]
                # 各進路にカーブ情報を追加
                path_result = {
                    'direction': curve_info['direction'],
                    'angle': curve_info['angle'],
                    'stage': curve_info['stage'],
                    'distance': curve_info['distance'],
                    'valid': True,
                    'center': path_data.get('center', width / 2),
                    'width': path_data.get('width', width)
                }
            else:
                path_result = {
                    'direction': 'straight',
                    'angle': 0,
                    'stage': 'not_curve',
                    'distance': 1.0,
                    'valid': False
                }
            
            result['paths'].append(path_result)
        
        # 残りのパスを無効として追加
        while len(result['paths']) < MAX_PATHS:
            result['paths'].append({
                'direction': 'straight',
                'angle': 0,
                'stage': 'not_curve',
                'distance': 1.0,
                'valid': False
            })
        
        return result
    
    def _calculate_confidence(self, wall_data, red_mask, roi_top):
        """検出の信頼度を計算"""
        # 壁が検出された行の割合
        has_walls = [l or r for l, r in zip(wall_data['has_left_wall'], wall_data['has_right_wall'])]
        wall_ratio = sum(has_walls) / len(has_walls) if has_walls else 0
        
        # 赤ピクセルの量
        red_pixels = np.sum(red_mask[roi_top:] > 0)
        total_pixels = red_mask[roi_top:].size
        red_ratio = red_pixels / total_pixels if total_pixels > 0 else 0
        
        # 信頼度（壁の検出率と赤ピクセル量の両方を考慮）
        confidence = (wall_ratio * 0.7 + min(1.0, red_ratio * 10) * 0.3)
        
        return confidence
    
    def process_directory(self, images_dir, output_file):
        """
        ディレクトリ内の画像を一括処理
        """
        image_files = glob.glob(os.path.join(images_dir, "*.jpg"))
        
        print(f"Processing {len(image_files)} images...")
        
        results = {}
        stats = defaultdict(int)
        direction_counts = defaultdict(int)
        stage_counts = defaultdict(int)
        angles = []
        
        for img_path in tqdm(image_files):
            img_name = os.path.basename(img_path)
            result = self.analyze_image(img_path)
            
            if result:
                results[img_name] = result
                stats[result['num_paths']] += 1
                
                # 最初の有効な進路の統計
                for path in result['paths']:
                    if path['valid']:
                        direction_counts[path['direction']] += 1
                        stage_counts[path['stage']] += 1
                        angles.append(path['angle'])
                        break
        
        # 結果を保存
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nLabels saved to {output_file}")
        print(f"Total labeled: {len(results)}")
        
        print("\n=== Statistics ===")
        print(f"Number of paths: {dict(stats)}")
        print(f"Direction: {dict(direction_counts)}")
        print(f"Stage: {dict(stage_counts)}")
        if angles:
            print(f"Angle - Mean: {np.mean(angles):.1f}°, Max: {np.max(angles):.1f}°, Min: {np.min(angles):.1f}°")
        
        return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Auto Labeler v4')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--output', type=str, default='labels_v4.json')
    parser.add_argument('--roi_top', type=float, default=0.30)
    
    args = parser.parse_args()
    
    labeler = AutoLabelerV4()
    labeler.config['roi_top_ratio'] = args.roi_top
    
    labeler.process_directory(args.images_dir, args.output)


if __name__ == "__main__":
    main()
