"""
リアルタイム推論用のユーティリティ
実際のミニカー制御システムとの統合用
"""

import torch
import numpy as np
from PIL import Image
from collections import deque
import time

from model import create_model
from dataset import get_inference_transform


class RealtimePredictor:
    """
    リアルタイム推論用クラス
    フレームバッファリングとスムージングをサポート
    """
    
    DIRECTION_LABELS = ['left', 'center', 'right']
    CURVE_TYPE_LABELS = ['straight', 'gentle', 'sharp']
    
    def __init__(self, checkpoint_path, model_type='resnet', 
                 image_size=224, device=None, smoothing_window=5):
        """
        Args:
            checkpoint_path: チェックポイントファイルのパス
            model_type: モデルタイプ
            image_size: 入力画像サイズ
            device: 使用するデバイス
            smoothing_window: スムージング用のウィンドウサイズ
        """
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.image_size = (image_size, image_size)
        self.smoothing_window = smoothing_window
        
        # モデルを読み込み
        self.model = create_model(
            model_type=model_type,
            pretrained=False,
            input_size=self.image_size if model_type == 'simple' else None
        )
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 画像変換
        self.transform = get_inference_transform(self.image_size)
        
        # スムージング用のバッファ
        self.angle_buffer = deque(maxlen=smoothing_window)
        self.curve_entry_buffer = deque(maxlen=smoothing_window)
        self.steering_buffer = deque(maxlen=smoothing_window)
        
        # パフォーマンス計測
        self.inference_times = deque(maxlen=100)
        
        print(f"RealtimePredictor initialized on {self.device}")
    
    def preprocess_frame(self, frame):
        """
        フレームを前処理
        
        Args:
            frame: numpy array (H, W, 3) BGR または RGB、または PIL.Image
        
        Returns:
            torch.Tensor: 前処理済みテンソル
        """
        if isinstance(frame, np.ndarray):
            # OpenCVのBGRからRGBに変換
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame = frame[:, :, ::-1]  # BGR to RGB
            frame = Image.fromarray(frame)
        
        return self.transform(frame).unsqueeze(0).to(self.device)
    
    @torch.no_grad()
    def predict_frame(self, frame, smooth=True):
        """
        単一フレームの予測
        
        Args:
            frame: 入力フレーム（numpy array または PIL.Image）
            smooth: スムージングを適用するか
        
        Returns:
            dict: 予測結果
        """
        start_time = time.time()
        
        # 前処理
        input_tensor = self.preprocess_frame(frame)
        
        # 推論
        outputs = self.model(input_tensor)
        
        # 後処理
        direction_probs = torch.softmax(outputs['direction'], dim=1)[0]
        direction_idx = direction_probs.argmax().item()
        
        curve_type_probs = torch.softmax(outputs['curve_type'], dim=1)[0]
        curve_type_idx = curve_type_probs.argmax().item()
        
        angle = outputs['angle'][0].item()
        curve_entry = outputs['curve_entry'][0].item()
        
        # バッファに追加
        self.angle_buffer.append(angle)
        self.curve_entry_buffer.append(curve_entry)
        
        # スムージング
        if smooth and len(self.angle_buffer) > 1:
            angle = np.mean(self.angle_buffer)
            curve_entry = np.mean(self.curve_entry_buffer)
        
        # ステアリング計算
        steering = self._calculate_steering(
            angle, curve_entry, 
            self.CURVE_TYPE_LABELS[curve_type_idx]
        )
        
        if smooth:
            self.steering_buffer.append(steering)
            steering = np.mean(self.steering_buffer)
        
        # パフォーマンス計測
        inference_time = time.time() - start_time
        self.inference_times.append(inference_time)
        
        return {
            'direction': self.DIRECTION_LABELS[direction_idx],
            'direction_confidence': direction_probs[direction_idx].item(),
            'curve_entry': curve_entry,
            'angle': angle,
            'curve_type': self.CURVE_TYPE_LABELS[curve_type_idx],
            'curve_type_confidence': curve_type_probs[curve_type_idx].item(),
            'steering': steering,
            'inference_time_ms': inference_time * 1000,
            'fps': 1.0 / inference_time if inference_time > 0 else 0
        }
    
    def _calculate_steering(self, angle, curve_entry, curve_type):
        """
        ステアリング値を計算
        
        Args:
            angle: 予測角度
            curve_entry: カーブ侵入度
            curve_type: カーブタイプ
        
        Returns:
            float: ステアリング値 (-1.0 〜 1.0)
        """
        # 基本ステアリング（角度ベース）
        base_steering = angle / 45.0
        
        # カーブタイプに応じた補正
        if curve_type == 'sharp':
            # 急カーブでは反応を強める
            base_steering *= 1.2
        elif curve_type == 'gentle':
            base_steering *= 1.0
        else:  # straight
            base_steering *= 0.8
        
        # カーブ侵入度に応じた補正
        # 深く侵入しているほど修正を強める
        correction = curve_entry * 0.3
        
        # 侵入方向に応じて修正を加える
        if base_steering > 0:  # 右に向いている
            base_steering += correction  # さらに右に修正
        else:  # 左に向いている
            base_steering -= correction  # さらに左に修正
        
        # クリッピング
        return max(-1.0, min(1.0, base_steering))
    
    def get_recommended_speed(self, curve_entry, curve_type):
        """
        推奨速度を計算
        
        Args:
            curve_entry: カーブ侵入度
            curve_type: カーブタイプ
        
        Returns:
            float: 推奨速度 (0.0 〜 1.0)
        """
        if curve_type == 'sharp':
            base_speed = 0.5
            reduction = curve_entry * 0.3
        elif curve_type == 'gentle':
            base_speed = 0.7
            reduction = curve_entry * 0.2
        else:  # straight
            base_speed = 1.0
            reduction = curve_entry * 0.1
        
        return max(0.3, base_speed - reduction)
    
    def get_stats(self):
        """パフォーマンス統計を取得"""
        if not self.inference_times:
            return {}
        
        times = list(self.inference_times)
        return {
            'avg_inference_time_ms': np.mean(times) * 1000,
            'min_inference_time_ms': np.min(times) * 1000,
            'max_inference_time_ms': np.max(times) * 1000,
            'avg_fps': 1.0 / np.mean(times) if np.mean(times) > 0 else 0
        }
    
    def reset_buffers(self):
        """バッファをリセット"""
        self.angle_buffer.clear()
        self.curve_entry_buffer.clear()
        self.steering_buffer.clear()


class ControlInterface:
    """
    制御システムとのインターフェース
    実際のハードウェアに合わせてカスタマイズ
    """
    
    def __init__(self, predictor):
        """
        Args:
            predictor: RealtimePredictor インスタンス
        """
        self.predictor = predictor
        self.is_running = False
        
        # 制御パラメータ
        self.max_steering_rate = 0.5  # 1フレームあたりの最大ステアリング変化
        self.last_steering = 0.0
    
    def process_frame(self, frame):
        """
        フレームを処理して制御コマンドを生成
        
        Args:
            frame: カメラからのフレーム
        
        Returns:
            dict: 制御コマンド
        """
        # 予測
        prediction = self.predictor.predict_frame(frame, smooth=True)
        
        # ステアリングのレート制限
        target_steering = prediction['steering']
        steering_diff = target_steering - self.last_steering
        
        if abs(steering_diff) > self.max_steering_rate:
            steering_diff = self.max_steering_rate * np.sign(steering_diff)
        
        smoothed_steering = self.last_steering + steering_diff
        self.last_steering = smoothed_steering
        
        # 推奨速度
        speed = self.predictor.get_recommended_speed(
            prediction['curve_entry'],
            prediction['curve_type']
        )
        
        return {
            'steering': smoothed_steering,
            'throttle': speed,
            'direction': prediction['direction'],
            'angle': prediction['angle'],
            'curve_entry': prediction['curve_entry'],
            'curve_type': prediction['curve_type'],
            'confidence': min(
                prediction['direction_confidence'],
                prediction['curve_type_confidence']
            )
        }
    
    def emergency_stop(self):
        """緊急停止"""
        return {
            'steering': 0.0,
            'throttle': 0.0,
            'brake': True
        }


def create_predictor_from_checkpoint(checkpoint_path, **kwargs):
    """
    チェックポイントから予測器を作成するヘルパー関数
    
    Args:
        checkpoint_path: チェックポイントファイルのパス
        **kwargs: RealtimePredictorに渡す追加引数
    
    Returns:
        RealtimePredictor インスタンス
    """
    return RealtimePredictor(checkpoint_path, **kwargs)


# 使用例
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--image', type=str, required=True)
    args = parser.parse_args()
    
    # 予測器を作成
    predictor = RealtimePredictor(args.checkpoint)
    
    # テスト画像で推論
    image = Image.open(args.image)
    result = predictor.predict_frame(image)
    
    print("\n=== Prediction Result ===")
    print(f"Direction: {result['direction']} ({result['direction_confidence']:.2%})")
    print(f"Curve Entry: {result['curve_entry']:.2%}")
    print(f"Angle: {result['angle']:.1f}°")
    print(f"Curve Type: {result['curve_type']} ({result['curve_type_confidence']:.2%})")
    print(f"Steering: {result['steering']:.3f}")
    print(f"Inference Time: {result['inference_time_ms']:.1f}ms")
    print(f"FPS: {result['fps']:.1f}")
