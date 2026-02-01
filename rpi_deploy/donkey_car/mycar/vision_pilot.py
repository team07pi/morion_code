"""
Vision Pilot for DonkeyCar
AutoLabelerV5とDonkeyControllerを使用した自動運転パイロット

DonkeyCarのパーツとして使用可能
"""

import os
import sys
import cv2
import numpy as np
import logging
import tempfile
from pathlib import Path

# 同ディレクトリからインポート
from auto_labeler_v5 import AutoLabelerV5
from donkey_controller import DonkeyController

logger = logging.getLogger(__name__)


class VisionPilot:
    """
    視覚ベースの自動運転パイロット
    AutoLabelerV5で道を検出し、DonkeyControllerで制御値を計算
    
    DonkeyCarのパーツとして使用:
    V.add(VisionPilot(), 
          inputs=['cam/image_array'],
          outputs=['pilot/angle', 'pilot/throttle'],
          run_condition='run_pilot')
    """
    
    def __init__(self, config=None, debug=False):
        """
        Args:
            config: DonkeyControllerの設定（Noneならデフォルト）
            debug: デバッグ出力を有効にするか
        """
        self.controller = DonkeyController(config)
        self.labeler = AutoLabelerV5()
        self.debug = debug
        self.frame_count = 0
        
        # 直接numpy配列を処理するためのキャッシュ
        self._last_steering = 0.0
        self._last_throttle = 0.0
        
        logger.info("VisionPilot initialized")
        
    def run(self, image):
        """
        DonkeyCarのrun()インターフェース
        
        Args:
            image: numpy array (BGR形式のカメラ画像)
            
        Returns:
            tuple: (steering, throttle)
                steering: -1.0（左最大）〜 1.0（右最大）
                throttle: 0.0（停止）〜 1.0（最大速度）
        """
        if image is None:
            logger.warning("VisionPilot: Received None image")
            return self._last_steering, self._last_throttle
        
        self.frame_count += 1
        
        try:
            # numpy配列を直接処理
            steering, throttle = self._process_image_array(image)
            
            # キャッシュを更新
            self._last_steering = steering
            self._last_throttle = throttle
            
            if self.debug and self.frame_count % 10 == 0:
                logger.info(f"VisionPilot: frame={self.frame_count}, "
                           f"steering={steering:.3f}, throttle={throttle:.3f}")
            
            return steering, throttle
            
        except Exception as e:
            logger.error(f"VisionPilot error: {e}")
            return self._last_steering, self._last_throttle
    
    def _process_image_array(self, image):
        """
        numpy配列を直接処理して制御値を計算
        
        Args:
            image: numpy array (BGR形式)
            
        Returns:
            tuple: (steering, throttle)
        """
        height, width = image.shape[:2]
        
        # 1. 赤い壁を検出
        red_mask = self.labeler.detect_red_walls(image)
        
        # 2. 地面を検出
        ground_mask = self.labeler.detect_ground(image, red_mask)
        
        # 3. ROIを適用
        ground_roi, roi_top = self.labeler.apply_roi(ground_mask, height)
        
        # 4. 中央最下部から繋がっている地面を抽出
        connected_mask = self.labeler.flood_fill_from_bottom_center(ground_roi, width, height)
        
        # 5. 進路領域を検出
        path_regions = self.labeler.find_path_regions(connected_mask, ground_roi, width, height, roi_top)
        
        # 6. 各進路を分析してラベルを生成
        path_infos = []
        for region in path_regions:
            path_info = self.labeler.analyze_path(region['mask'], width, height, roi_top)
            path_info['is_main'] = region['is_main']
            path_info['area'] = int(region['area'])
            path_infos.append(path_info)
        
        # 足りない分はダミー
        while len(path_infos) < 3:
            path_infos.append({
                'direction': 'straight',
                'angle': 0.0,
                'stage': 'not_curve',
                'distance': 1.0,
                'valid': False,
            })
        
        # 信頼度
        roi_area = (height - roi_top) * width
        connected_area = np.sum(connected_mask > 0)
        confidence = float(min(1.0, connected_area / (roi_area * 0.5)))
        
        # ラベル情報を構築
        label = {
            'num_paths': len([p for p in path_infos if p.get('valid', False)]),
            'paths': path_infos,
            'confidence': confidence,
        }
        
        # 7. 制御値を計算
        steering, throttle = self.controller.compute_control(label)
        
        return steering, throttle
    
    def run_threaded(self, image):
        """
        スレッド版のrun（threaded=Trueの場合に使用）
        現在は同期版と同じ実装
        """
        return self.run(image)
    
    def shutdown(self):
        """シャットダウン処理"""
        logger.info("VisionPilot shutdown")


class VisionPilotWithVisualization(VisionPilot):
    """
    デバッグ用の可視化機能付きパイロット
    処理結果を画像で可視化してWebUIに表示
    """
    
    def __init__(self, config=None, debug=True):
        super().__init__(config, debug)
        self._last_vis_image = None
    
    def run(self, image):
        """
        可視化付きのrun
        
        Returns:
            tuple: (steering, throttle, vis_image)
        """
        if image is None:
            return self._last_steering, self._last_throttle
        
        steering, throttle = super().run(image)
        
        # 可視化画像を生成
        self._last_vis_image = self._create_visualization(
            image, steering, throttle
        )
        
        return steering, throttle
    
    def run_with_visualization(self, image):
        """
        可視化画像も返すバージョン
        
        Returns:
            tuple: (steering, throttle, vis_image)
        """
        steering, throttle = self.run(image)
        return steering, throttle, self._last_vis_image
    
    def _create_visualization(self, image, steering, throttle):
        """
        処理結果を可視化
        """
        vis = image.copy()
        height, width = vis.shape[:2]
        
        # 検出結果をオーバーレイ
        red_mask = self.labeler.detect_red_walls(image)
        ground_mask = self.labeler.detect_ground(image, red_mask)
        ground_roi, roi_top = self.labeler.apply_roi(ground_mask, height)
        connected_mask = self.labeler.flood_fill_from_bottom_center(ground_roi, width, height)
        
        # ROI線
        cv2.line(vis, (0, roi_top), (width, roi_top), (255, 255, 0), 1)
        
        # 検出された道を緑で表示
        overlay = vis.copy()
        overlay[connected_mask > 0] = [0, 255, 0]
        vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)
        
        # ステアリング表示
        center_x = width // 2
        steering_offset = int(steering * width // 4)
        end_x = center_x + steering_offset
        
        cv2.line(vis, (center_x, height - 5), (end_x, height // 2), (0, 0, 255), 2)
        cv2.circle(vis, (end_x, height // 2), 5, (0, 0, 255), -1)
        
        # テキスト情報
        info_text = f"S:{steering:+.2f} T:{throttle:.2f}"
        cv2.putText(vis, info_text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return vis


class SimplePilot:
    """
    超シンプル版パイロット
    最小限の処理でステアリングとスロットルを計算
    CPUリソースが限られる場合に使用
    """
    
    def __init__(self, throttle=0.3, debug=False):
        """
        Args:
            throttle: 固定スロットル値
            debug: デバッグ出力
        """
        self.fixed_throttle = throttle
        self.debug = debug
        self.labeler = AutoLabelerV5()
        
    def run(self, image):
        """
        シンプルなステアリング計算
        """
        if image is None:
            return 0.0, 0.0
        
        height, width = image.shape[:2]
        
        # 赤い壁と地面を検出
        red_mask = self.labeler.detect_red_walls(image)
        ground_mask = self.labeler.detect_ground(image, red_mask)
        ground_roi, roi_top = self.labeler.apply_roi(ground_mask, height)
        connected_mask = self.labeler.flood_fill_from_bottom_center(ground_roi, width, height)
        
        # 道の中心を計算（シンプルに下半分の平均）
        mid_row = (roi_top + height) // 2
        bottom_region = connected_mask[mid_row:, :]
        
        if np.sum(bottom_region > 0) > 100:
            # 道のある部分の平均X座標
            ys, xs = np.where(bottom_region > 0)
            center_x = np.mean(xs)
            
            # 画面中央からのオフセット
            offset = (center_x - width / 2) / (width / 2)
            
            # ステアリング（単純な比例制御）
            steering = np.clip(offset * 0.8, -1.0, 1.0)
        else:
            # 道が見えない場合は直進
            steering = 0.0
        
        return float(steering), self.fixed_throttle


def create_pilot(model_type='vision', config=None, debug=False):
    """
    パイロットのファクトリ関数
    
    Args:
        model_type: 'vision', 'vision_debug', 'simple'
        config: 設定辞書
        debug: デバッグモード
        
    Returns:
        パイロットインスタンス
    """
    if model_type == 'vision':
        return VisionPilot(config, debug)
    elif model_type == 'vision_debug':
        return VisionPilotWithVisualization(config, debug)
    elif model_type == 'simple':
        return SimplePilot(debug=debug)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


# DonkeyCarのパーツ登録用のヘルパー関数
def add_vision_pilot(V, cfg, run_condition='run_pilot'):
    """
    VehicleにVisionPilotを追加するヘルパー関数
    
    Usage in manage.py:
        from vision_pilot import add_vision_pilot
        add_vision_pilot(V, cfg)
    """
    debug = getattr(cfg, 'VISION_PILOT_DEBUG', False)
    
    pilot = VisionPilot(debug=debug)
    
    V.add(pilot,
          inputs=['cam/image_array'],
          outputs=['pilot/angle', 'pilot/throttle'],
          run_condition=run_condition)
    
    logger.info("VisionPilot added to vehicle")
    return pilot


if __name__ == "__main__":
    """テスト実行"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Vision Pilot Test")
    parser.add_argument('image', type=str, nargs='?', help='テスト画像パス')
    parser.add_argument('--debug', action='store_true', help='デバッグモード')
    
    args = parser.parse_args()
    
    if args.image:
        # テスト画像で実行
        pilot = VisionPilot(debug=args.debug)
        
        image = cv2.imread(args.image)
        if image is None:
            print(f"Error: Cannot read image {args.image}")
            sys.exit(1)
        
        steering, throttle = pilot.run(image)
        
        print(f"Image: {args.image}")
        print(f"Steering: {steering:+.3f} ({'←左' if steering < -0.1 else '→右' if steering > 0.1 else '直進'})")
        print(f"Throttle: {throttle:.3f}")
        
        # 可視化
        vis_pilot = VisionPilotWithVisualization(debug=args.debug)
        _, _, vis_image = vis_pilot.run_with_visualization(image)
        
        if vis_image is not None:
            cv2.imshow("Vision Pilot Debug", vis_image)
            print("Press any key to exit...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        print("Usage: python vision_pilot.py <image_path> [--debug]")
