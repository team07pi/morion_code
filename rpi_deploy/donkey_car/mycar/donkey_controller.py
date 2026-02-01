"""
DonkeyCar コントローラー
ラベル情報からスロットルとステアリングの値を計算

DonkeyCar標準:
- steering: -1.0（左最大）〜 1.0（右最大）
- throttle: 0.0（停止）〜 1.0（最大速度）
"""

import numpy as np
from auto_labeler_v5 import AutoLabelerV5


class DonkeyController:
    """
    ラベル情報からDonkeyCar用の制御値を計算
    """
    
    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.labeler = AutoLabelerV5()
    
    def _default_config(self):
        return {
            # ステアリング設定
            'steering_gain': 1.0,           # ステアリングの全体的なゲイン
            'max_steering': 1.0,            # 最大ステアリング値
            'straight_deadzone': 5.0,       # straight判定時のデッドゾーン（px）
            'steering_offset_scale': 0.02,  # forward_offsetからステアリングへの変換係数
            'steering_angle_scale': 0.015,  # angleからステアリングへの変換係数
            
            # スロットル設定
            'base_throttle': 0.3,           # 基本スロットル
            'max_throttle': 0.5,            # 最大スロットル
            'min_throttle': 0.15,           # 最小スロットル（停止しない）
            'curve_throttle_reduction': 0.3, # カーブ時のスロットル減少率
            
            # 画像サイズ（正規化用）
            'image_width': 640,
        }
    
    def get_control_from_image(self, image_path):
        """
        画像からスロットルとステアリングを計算
        
        Args:
            image_path: 画像ファイルパス
            
        Returns:
            dict: {
                'steering': float,  # -1.0 〜 1.0
                'throttle': float,  # 0.0 〜 1.0
                'label': dict,      # 元のラベル情報
            }
        """
        # ラベル情報を取得
        label = self.labeler.analyze_image(image_path)
        
        # 制御値を計算
        steering, throttle = self.compute_control(label)
        
        return {
            'steering': steering,
            'throttle': throttle,
            'label': label,
        }
    
    def compute_control(self, label):
        """
        ラベル情報からスロットルとステアリングを計算
        
        Args:
            label: auto_labeler_v5の出力
            
        Returns:
            tuple: (steering, throttle)
        """
        if label is None or label.get('num_paths', 0) == 0:
            # 道が見つからない場合は停止
            return 0.0, 0.0
        
        # メインパスを取得
        paths = label.get('paths', [])
        main_path = None
        
        for path in paths:
            if path.get('valid', False):
                if path.get('is_main', False):
                    main_path = path
                    break
                elif main_path is None:
                    main_path = path
        
        if main_path is None:
            return 0.0, 0.0
        
        # ステアリングを計算
        steering = self._compute_steering(main_path)
        
        # スロットルを計算
        throttle = self._compute_throttle(main_path)
        
        return steering, throttle
    
    def _compute_steering(self, path):
        """
        ステアリング値を計算
        
        ステアリングは以下の要素から計算:
        1. forward_offset: 道の先の中心位置のオフセット
        2. angle: 道の曲がり角度
        3. direction: 左/右/直進
        """
        direction = path.get('direction', 'straight')
        angle = path.get('angle', 0)
        debug = path.get('debug', {})
        forward_offset = debug.get('forward_offset', 0)
        
        config = self.config
        
        # 基本ステアリング値（forward_offsetベース）
        # 右にオフセット → プラス（右にステアリング）
        steering = forward_offset * config['steering_offset_scale']
        
        # 角度による補正
        if direction == 'right':
            steering += angle * config['steering_angle_scale']
        elif direction == 'left':
            steering -= angle * config['steering_angle_scale']
        
        # ゲイン適用
        steering *= config['steering_gain']
        
        # クリッピング
        steering = np.clip(steering, -config['max_steering'], config['max_steering'])
        
        return float(steering)
    
    def _compute_throttle(self, path):
        """
        スロットル値を計算
        
        スロットルは以下の要素から計算:
        1. stage: カーブの段階
        2. angle: 曲がり角度（大きいほど減速）
        3. distance: 道の見える距離
        """
        direction = path.get('direction', 'straight')
        angle = path.get('angle', 0)
        stage = path.get('stage', 'not_curve')
        distance = path.get('distance', 1.0)
        
        config = self.config
        
        # 基本スロットル
        throttle = config['base_throttle']
        
        # 直進時は少し速く
        if direction == 'straight' and angle < 10:
            throttle = config['max_throttle']
        
        # カーブ時は減速
        if direction in ['left', 'right'] or angle > 15:
            # 角度に応じて減速
            reduction = min(1.0, angle / 60.0) * config['curve_throttle_reduction']
            throttle -= reduction
        
        # 段階による調整
        if stage == 'entering':
            throttle *= 0.9  # カーブに入る時は少し減速
        elif stage == 'middle':
            throttle *= 0.85  # カーブ中は更に減速
        
        # 距離が短い場合は減速
        if distance < 0.5:
            throttle *= 0.8
        
        # クリッピング
        throttle = np.clip(throttle, config['min_throttle'], config['max_throttle'])
        
        return float(throttle)
    
    def get_control_info_string(self, steering, throttle, label=None):
        """
        デバッグ用の情報文字列を生成
        """
        lines = []
        lines.append("=== DonkeyCar Control ===")
        lines.append(f"Steering: {steering:+.3f} ({'←左' if steering < -0.1 else '→右' if steering > 0.1 else '直進'})")
        lines.append(f"Throttle: {throttle:.3f} ({throttle*100:.0f}%)")
        
        if label:
            paths = label.get('paths', [])
            for i, path in enumerate(paths):
                if path.get('valid', False) and path.get('is_main', False):
                    lines.append(f"\nMain Path:")
                    lines.append(f"  Direction: {path.get('direction', 'N/A')}")
                    lines.append(f"  Angle: {path.get('angle', 0):.1f}°")
                    lines.append(f"  Stage: {path.get('stage', 'N/A')}")
                    break
        
        return '\n'.join(lines)


class DonkeyPilot:
    """
    DonkeyCar用のパイロットクラス
    DonkeyCarのパーツとして使用可能
    """
    
    def __init__(self, config=None):
        self.controller = DonkeyController(config)
        self.running = True
    
    def run(self, image):
        """
        DonkeyCarのrun()インターフェース
        
        Args:
            image: numpy array (カメラ画像)
            
        Returns:
            tuple: (steering, throttle)
        """
        if image is None:
            return 0.0, 0.0
        
        # 画像を一時保存してラベル分析
        # 注: 実際のDonkeyCarでは直接numpy配列を処理するよう改良が必要
        import tempfile
        import cv2
        
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            temp_path = f.name
            cv2.imwrite(temp_path, image)
        
        try:
            result = self.controller.get_control_from_image(temp_path)
            return result['steering'], result['throttle']
        finally:
            import os
            os.unlink(temp_path)
    
    def shutdown(self):
        self.running = False


# リアルタイム推論用のシンプルな関数
def get_steering_throttle(image_path):
    """
    画像パスからステアリングとスロットルを取得するシンプルな関数
    
    Args:
        image_path: 画像ファイルパス
        
    Returns:
        tuple: (steering, throttle)
    """
    controller = DonkeyController()
    result = controller.get_control_from_image(image_path)
    return result['steering'], result['throttle']


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="DonkeyCar Controller")
    parser.add_argument('image', type=str, nargs='?', help='画像ファイルパス')
    parser.add_argument('--test-dir', type=str, help='テスト用画像ディレクトリ')
    
    args = parser.parse_args()
    
    controller = DonkeyController()
    
    if args.image:
        # 単一画像のテスト
        result = controller.get_control_from_image(args.image)
        print(controller.get_control_info_string(
            result['steering'], 
            result['throttle'], 
            result['label']
        ))
        print(f"\n>>> steering={result['steering']:.3f}, throttle={result['throttle']:.3f}")
        
    elif args.test_dir:
        # ディレクトリ内の画像をテスト
        from pathlib import Path
        
        image_files = list(Path(args.test_dir).glob("*.jpg"))[:10]
        
        print("Testing DonkeyCar Controller")
        print("=" * 50)
        
        for img_path in image_files:
            result = controller.get_control_from_image(str(img_path))
            steering = result['steering']
            throttle = result['throttle']
            
            # 方向の視覚的表示
            steer_bar = "=" * int(abs(steering) * 20)
            if steering < 0:
                steer_vis = f"{'←':>10}{steer_bar:>20}"
            else:
                steer_vis = f"{steer_bar:<20}{'→':<10}"
            
            print(f"{img_path.name}: S={steering:+.2f} T={throttle:.2f} [{steer_vis}]")
    
    else:
        print("Usage: python donkey_controller.py <image_path>")
        print("       python donkey_controller.py --test-dir <directory>")
