"""
推論スクリプト
学習済みモデルを使用して画像から予測を行う
"""

import os
import argparse
import json
import torch
from PIL import Image
import numpy as np

from model import create_model
from dataset import get_inference_transform, MiniCarDataset


class MiniCarPredictor:
    """
    学習済みモデルを使用した推論クラス
    """
    
    # ラベルのリバースマッピング
    DIRECTION_LABELS = ['left', 'center', 'right']
    CURVE_TYPE_LABELS = ['straight', 'gentle', 'sharp']
    
    def __init__(self, checkpoint_path, model_type='resnet', 
                 image_size=224, device=None):
        """
        Args:
            checkpoint_path: チェックポイントファイルのパス
            model_type: モデルタイプ ('resnet' or 'simple')
            image_size: 入力画像サイズ
            device: 使用するデバイス
        """
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.image_size = (image_size, image_size)
        
        # モデルを作成・読み込み
        self.model = create_model(
            model_type=model_type,
            pretrained=False,
            input_size=self.image_size if model_type == 'simple' else None
        )
        
        # チェックポイントを読み込み
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 画像変換
        self.transform = get_inference_transform(self.image_size)
        
        print(f"Model loaded from {checkpoint_path}")
        print(f"Using device: {self.device}")
    
    def predict(self, image):
        """
        単一画像の予測
        
        Args:
            image: PIL.Image または画像ファイルパス
        
        Returns:
            dict: 予測結果
        """
        # 画像を読み込み
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        # 変換を適用
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 予測
        with torch.no_grad():
            outputs = self.model(input_tensor)
        
        # 結果を整形
        direction_probs = torch.softmax(outputs['direction'], dim=1)[0]
        direction_idx = direction_probs.argmax().item()
        
        curve_type_probs = torch.softmax(outputs['curve_type'], dim=1)[0]
        curve_type_idx = curve_type_probs.argmax().item()
        
        result = {
            'direction': {
                'label': self.DIRECTION_LABELS[direction_idx],
                'confidence': direction_probs[direction_idx].item(),
                'probabilities': {
                    label: prob.item() 
                    for label, prob in zip(self.DIRECTION_LABELS, direction_probs)
                }
            },
            'curve_entry': outputs['curve_entry'][0].item(),
            'angle': outputs['angle'][0].item(),
            'curve_type': {
                'label': self.CURVE_TYPE_LABELS[curve_type_idx],
                'confidence': curve_type_probs[curve_type_idx].item(),
                'probabilities': {
                    label: prob.item() 
                    for label, prob in zip(self.CURVE_TYPE_LABELS, curve_type_probs)
                }
            }
        }
        
        return result
    
    def predict_batch(self, images):
        """
        バッチ予測
        
        Args:
            images: 画像のリスト（PIL.Image または ファイルパス）
        
        Returns:
            list[dict]: 予測結果のリスト
        """
        results = []
        for img in images:
            result = self.predict(img)
            results.append(result)
        return results
    
    def get_steering_command(self, image):
        """
        画像からステアリングコマンドを取得（実際の制御用）
        
        Args:
            image: PIL.Image または画像ファイルパス
        
        Returns:
            dict: ステアリング情報
        """
        prediction = self.predict(image)
        
        # 基本的なステアリング値を角度から計算
        angle = prediction['angle']
        
        # ステアリング値を -1.0 〜 1.0 に正規化
        steering = angle / 45.0
        steering = max(-1.0, min(1.0, steering))
        
        # カーブ侵入度に基づく速度調整
        curve_entry = prediction['curve_entry']
        curve_type = prediction['curve_type']['label']
        
        # 推奨速度（0-1の範囲）
        if curve_type == 'sharp':
            recommended_speed = max(0.3, 1.0 - curve_entry * 0.7)
        elif curve_type == 'gentle':
            recommended_speed = max(0.5, 1.0 - curve_entry * 0.4)
        else:  # straight
            recommended_speed = 1.0 - curve_entry * 0.2
        
        return {
            'steering': steering,
            'recommended_speed': recommended_speed,
            'direction': prediction['direction']['label'],
            'angle': angle,
            'curve_entry': curve_entry,
            'curve_type': curve_type,
            'confidence': min(
                prediction['direction']['confidence'],
                prediction['curve_type']['confidence']
            )
        }


def visualize_prediction(image_path, prediction, save_path=None):
    """予測結果を可視化"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    # 画像を読み込み
    img = Image.open(image_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 画像を表示
    axes[0].imshow(img)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    # 予測結果を表示
    info_text = f"""
Prediction Results
==================

Direction: {prediction['direction']['label']} 
  Confidence: {prediction['direction']['confidence']:.2%}

Curve Entry: {prediction['curve_entry']:.2%}

Angle: {prediction['angle']:.1f}°

Curve Type: {prediction['curve_type']['label']}
  Confidence: {prediction['curve_type']['confidence']:.2%}

Direction Probabilities:
  Left:   {prediction['direction']['probabilities']['left']:.2%}
  Center: {prediction['direction']['probabilities']['center']:.2%}
  Right:  {prediction['direction']['probabilities']['right']:.2%}

Curve Type Probabilities:
  Straight: {prediction['curve_type']['probabilities']['straight']:.2%}
  Gentle:   {prediction['curve_type']['probabilities']['gentle']:.2%}
  Sharp:    {prediction['curve_type']['probabilities']['sharp']:.2%}
"""
    
    axes[1].text(0.1, 0.5, info_text, transform=axes[1].transAxes,
                 fontsize=10, verticalalignment='center', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Run inference on images')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to a single image')
    parser.add_argument('--images_dir', type=str, default=None,
                        help='Path to directory of images')
    parser.add_argument('--model_type', type=str, default='resnet',
                        choices=['resnet', 'simple'])
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--output', type=str, default='predictions.json',
                        help='Output file for predictions')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize predictions')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    # 予測器を作成
    predictor = MiniCarPredictor(
        args.checkpoint,
        model_type=args.model_type,
        image_size=args.image_size
    )
    
    if args.image:
        # 単一画像の予測
        print(f"\nPredicting for: {args.image}")
        prediction = predictor.predict(args.image)
        
        print("\n=== Prediction Results ===")
        print(f"Direction: {prediction['direction']['label']} "
              f"({prediction['direction']['confidence']:.2%})")
        print(f"Curve Entry: {prediction['curve_entry']:.2%}")
        print(f"Angle: {prediction['angle']:.1f}°")
        print(f"Curve Type: {prediction['curve_type']['label']} "
              f"({prediction['curve_type']['confidence']:.2%})")
        
        # ステアリングコマンド
        command = predictor.get_steering_command(args.image)
        print("\n=== Steering Command ===")
        print(f"Steering: {command['steering']:.3f}")
        print(f"Recommended Speed: {command['recommended_speed']:.2f}")
        
        if args.visualize:
            visualize_prediction(args.image, prediction, 'prediction_result.png')
    
    elif args.images_dir:
        # ディレクトリ内の画像を予測
        import glob
        
        image_files = sorted(glob.glob(os.path.join(args.images_dir, '*.jpg')))
        print(f"\nFound {len(image_files)} images")
        
        all_predictions = {}
        for img_path in image_files:
            img_name = os.path.basename(img_path)
            prediction = predictor.predict(img_path)
            all_predictions[img_name] = prediction
        
        # 結果を保存
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(all_predictions, f, indent=2, ensure_ascii=False)
        print(f"\nPredictions saved to {args.output}")
        
        # サンプルを可視化
        if args.visualize:
            os.makedirs('visualizations', exist_ok=True)
            sample_files = image_files[:args.num_samples]
            for img_path in sample_files:
                img_name = os.path.basename(img_path)
                prediction = all_predictions[img_name]
                save_path = os.path.join('visualizations', 
                                         f'{os.path.splitext(img_name)[0]}_pred.png')
                visualize_prediction(img_path, prediction, save_path)
    
    else:
        print("Please specify --image or --images_dir")


if __name__ == "__main__":
    main()
