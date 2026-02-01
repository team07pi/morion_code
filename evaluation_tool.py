"""
インタラクティブ評価ツール

GUIでランダム画像の予測結果を表示し、
ユーザーが評価スコアを入力できるツールです。
"""

import os
import sys
import json
import random
import glob
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from datetime import datetime

import torch
import numpy as np

from model import SimpleCNNModel, MiniCarVisionModel
from inference import MiniCarPredictor


class EvaluationTool:
    """
    インタラクティブな評価ツール
    """
    
    def __init__(self, root, images_dir='images', checkpoint_path=None, 
                 model_type='simple', image_size=120, n_samples=10):
        """
        Args:
            root: Tkinterルートウィンドウ
            images_dir: 画像ディレクトリ
            checkpoint_path: モデルチェックポイント
            model_type: モデルタイプ
            image_size: 画像サイズ
            n_samples: 評価サンプル数
        """
        self.root = root
        self.images_dir = images_dir
        self.n_samples = n_samples
        
        # 予測器を初期化
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.predictor = MiniCarPredictor(
                checkpoint_path=checkpoint_path,
                model_type=model_type,
                device=device,
                image_size=image_size
            )
        else:
            self.predictor = None
            messagebox.showwarning("Warning", "No checkpoint found. Using auto-labels only.")
        
        # サンプル画像を選択
        self.image_files = self._get_sample_images()
        self.current_index = 0
        self.scores = {}
        
        # 結果保存用
        self.results = []
        
        # UIをセットアップ
        self._setup_ui()
        
        # 最初の画像を表示
        if self.image_files:
            self._show_current_image()
    
    def _get_sample_images(self):
        """ランダムサンプル画像を取得"""
        all_images = glob.glob(os.path.join(self.images_dir, "*.jpg"))
        return random.sample(all_images, min(self.n_samples, len(all_images)))
    
    def _setup_ui(self):
        """UIをセットアップ"""
        self.root.title("Model Evaluation Tool")
        
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 画像表示エリア
        self.image_frame = ttk.LabelFrame(main_frame, text="Image", padding=5)
        self.image_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.image_label = ttk.Label(self.image_frame)
        self.image_label.pack()
        
        # 予測結果表示
        self.prediction_frame = ttk.LabelFrame(main_frame, text="Model Prediction", padding=10)
        self.prediction_frame.pack(fill=tk.X, pady=5)
        
        # 予測結果のラベル
        self.pred_direction_var = tk.StringVar(value="Direction: -")
        self.pred_curve_var = tk.StringVar(value="Curve Entry: -")
        self.pred_angle_var = tk.StringVar(value="Angle: -")
        self.pred_type_var = tk.StringVar(value="Curve Type: -")
        
        ttk.Label(self.prediction_frame, textvariable=self.pred_direction_var, 
                  font=('Consolas', 11)).pack(anchor=tk.W)
        ttk.Label(self.prediction_frame, textvariable=self.pred_curve_var,
                  font=('Consolas', 11)).pack(anchor=tk.W)
        ttk.Label(self.prediction_frame, textvariable=self.pred_angle_var,
                  font=('Consolas', 11)).pack(anchor=tk.W)
        ttk.Label(self.prediction_frame, textvariable=self.pred_type_var,
                  font=('Consolas', 11)).pack(anchor=tk.W)
        
        # 評価スコア入力
        score_frame = ttk.LabelFrame(main_frame, text="Your Evaluation", padding=10)
        score_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(score_frame, text="How accurate is this prediction? (0=Wrong, 5=Okay, 10=Perfect)").pack()
        
        # スコアスケール
        self.score_var = tk.IntVar(value=5)
        
        score_slider_frame = ttk.Frame(score_frame)
        score_slider_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(score_slider_frame, text="0").pack(side=tk.LEFT)
        self.score_slider = ttk.Scale(score_slider_frame, from_=0, to=10, 
                                       variable=self.score_var, orient=tk.HORIZONTAL,
                                       length=300)
        self.score_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        ttk.Label(score_slider_frame, text="10").pack(side=tk.LEFT)
        
        self.score_display = ttk.Label(score_slider_frame, textvariable=self.score_var,
                                       font=('Arial', 14, 'bold'))
        self.score_display.pack(side=tk.LEFT, padx=10)
        
        # クイックボタン
        quick_frame = ttk.Frame(score_frame)
        quick_frame.pack(fill=tk.X, pady=5)
        
        for i, (text, val) in enumerate([("Wrong (0)", 0), ("Poor (3)", 3), 
                                          ("Okay (5)", 5), ("Good (7)", 7), 
                                          ("Perfect (10)", 10)]):
            btn = ttk.Button(quick_frame, text=text, 
                            command=lambda v=val: self.score_var.set(v))
            btn.pack(side=tk.LEFT, padx=5)
        
        # ナビゲーションボタン
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=10)
        
        self.prev_btn = ttk.Button(nav_frame, text="← Previous", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT)
        
        self.progress_var = tk.StringVar(value="1 / 10")
        ttk.Label(nav_frame, textvariable=self.progress_var, 
                  font=('Arial', 12)).pack(side=tk.LEFT, padx=20)
        
        self.next_btn = ttk.Button(nav_frame, text="Next →", command=self._next_image)
        self.next_btn.pack(side=tk.LEFT)
        
        ttk.Separator(nav_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=20, fill=tk.Y)
        
        self.finish_btn = ttk.Button(nav_frame, text="Finish Evaluation", 
                                     command=self._finish_evaluation)
        self.finish_btn.pack(side=tk.RIGHT)
        
        # 平均スコア表示
        self.avg_score_var = tk.StringVar(value="Average Score: -")
        ttk.Label(main_frame, textvariable=self.avg_score_var,
                  font=('Arial', 12, 'bold')).pack(pady=5)
        
        # キーボードバインド
        self.root.bind('<Left>', lambda e: self._prev_image())
        self.root.bind('<Right>', lambda e: self._next_image())
        self.root.bind('<Return>', lambda e: self._next_image())
        
        for i in range(10):
            self.root.bind(str(i), lambda e, v=i: self.score_var.set(v))
    
    def _show_current_image(self):
        """現在の画像を表示"""
        if not self.image_files:
            return
        
        img_path = self.image_files[self.current_index]
        
        # 画像を読み込み・表示
        img = Image.open(img_path)
        img = img.resize((400, 300), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.configure(image=self.photo)
        
        # ファイル名を表示
        self.image_frame.configure(text=f"Image: {os.path.basename(img_path)}")
        
        # 予測を実行
        if self.predictor:
            result = self.predictor.predict(img_path)
            # 予測結果の形式に対応
            direction = result['direction']['label'] if isinstance(result['direction'], dict) else result['direction']
            direction_conf = result['direction']['confidence'] if isinstance(result['direction'], dict) else 1.0
            curve_type = result['curve_type']['label'] if isinstance(result['curve_type'], dict) else result['curve_type']
            
            self.pred_direction_var.set(
                f"Direction: {direction} ({direction_conf:.1%})"
            )
            self.pred_curve_var.set(f"Curve Entry: {result['curve_entry']:.1%}")
            self.pred_angle_var.set(f"Angle: {result['angle']:.1f}°")
            self.pred_type_var.set(f"Curve Type: {curve_type}")
        else:
            self.pred_direction_var.set("Direction: (No model loaded)")
            self.pred_curve_var.set("Curve Entry: -")
            self.pred_angle_var.set("Angle: -")
            self.pred_type_var.set("Curve Type: -")
        
        # 前回のスコアがあれば復元
        if img_path in self.scores:
            self.score_var.set(self.scores[img_path])
        else:
            self.score_var.set(5)
        
        # プログレス更新
        self.progress_var.set(f"{self.current_index + 1} / {len(self.image_files)}")
        
        # ボタン状態更新
        self.prev_btn.configure(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.next_btn.configure(
            text="Next →" if self.current_index < len(self.image_files) - 1 else "Finish"
        )
    
    def _save_current_score(self):
        """現在のスコアを保存"""
        if self.image_files:
            img_path = self.image_files[self.current_index]
            self.scores[img_path] = self.score_var.get()
            self._update_average()
    
    def _update_average(self):
        """平均スコアを更新"""
        if self.scores:
            avg = sum(self.scores.values()) / len(self.scores)
            self.avg_score_var.set(f"Average Score: {avg:.1f} / 10")
    
    def _prev_image(self):
        """前の画像へ"""
        self._save_current_score()
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current_image()
    
    def _next_image(self):
        """次の画像へ"""
        self._save_current_score()
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self._show_current_image()
        else:
            self._finish_evaluation()
    
    def _finish_evaluation(self):
        """評価を終了"""
        self._save_current_score()
        
        if len(self.scores) < len(self.image_files):
            result = messagebox.askyesno(
                "Incomplete",
                f"You've evaluated {len(self.scores)} of {len(self.image_files)} images.\n"
                "Finish anyway?"
            )
            if not result:
                return
        
        # 結果を計算
        avg_score = sum(self.scores.values()) / len(self.scores) if self.scores else 0
        
        # 結果を保存
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(self.image_files),
            'evaluated_images': len(self.scores),
            'average_score': avg_score,
            'individual_scores': {
                os.path.basename(k): v for k, v in self.scores.items()
            },
            'recommendation': self._get_recommendation(avg_score)
        }
        
        # 結果ファイルを保存
        result_file = f"evaluation_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # 結果を表示
        messagebox.showinfo(
            "Evaluation Complete",
            f"Average Score: {avg_score:.1f} / 10\n\n"
            f"Recommendation: {self.results['recommendation']}\n\n"
            f"Results saved to: {result_file}"
        )
        
        self.root.quit()
    
    def _get_recommendation(self, score):
        """スコアに基づく推奨を取得"""
        if score >= 8:
            return "Excellent! Model is ready for use."
        elif score >= 6:
            return "Good. Consider minor adjustments."
        elif score >= 4:
            return "Acceptable. More training recommended."
        else:
            return "Poor. Significant retraining needed."


def find_latest_checkpoint(work_dir='unsupervised_work'):
    """最新のチェックポイントを探す"""
    checkpoints_dir = os.path.join(work_dir, 'checkpoints')
    
    if not os.path.exists(checkpoints_dir):
        return None
    
    # イテレーションディレクトリを探す
    iter_dirs = sorted(glob.glob(os.path.join(checkpoints_dir, 'iter*')))
    
    if not iter_dirs:
        return None
    
    # 最新のbest.pthを探す
    for iter_dir in reversed(iter_dirs):
        best_path = os.path.join(iter_dir, 'best.pth')
        if os.path.exists(best_path):
            return best_path
    
    return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Interactive Evaluation Tool')
    parser.add_argument('--images_dir', type=str, default='images',
                        help='Path to images directory')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--model_type', type=str, choices=['simple', 'resnet'],
                        default='simple', help='Model type')
    parser.add_argument('--image_size', type=int, default=120,
                        help='Image size')
    parser.add_argument('--samples', type=int, default=10,
                        help='Number of samples to evaluate')
    parser.add_argument('--work_dir', type=str, default='unsupervised_work',
                        help='Working directory (for auto-finding checkpoint)')
    
    args = parser.parse_args()
    
    # チェックポイントを自動検索
    checkpoint = args.checkpoint
    if checkpoint is None:
        # 既存のチェックポイントを探す
        checkpoint = find_latest_checkpoint(args.work_dir)
        if checkpoint is None:
            # checkpointsディレクトリも探す
            if os.path.exists('checkpoints/best.pth'):
                checkpoint = 'checkpoints/best.pth'
    
    if checkpoint:
        print(f"Using checkpoint: {checkpoint}")
    else:
        print("No checkpoint found. Will show auto-labels only.")
    
    # GUIを起動
    root = tk.Tk()
    app = EvaluationTool(
        root,
        images_dir=args.images_dir,
        checkpoint_path=checkpoint,
        model_type=args.model_type,
        image_size=args.image_size,
        n_samples=args.samples
    )
    root.mainloop()


if __name__ == "__main__":
    main()
