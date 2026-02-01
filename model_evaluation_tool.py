"""
モデル評価ツール
学習済みモデルの予測精度を視覚的に確認・評価するGUIツール

表示内容:
- 元画像
- モデルの予測結果
- 自動ラベル（正解）との比較
"""

import os
import sys
import json
import random
import glob
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw
import cv2
import numpy as np
from datetime import datetime
import torch

# 定数
MAX_PATHS = 3


class ModelEvaluationTool:
    """
    モデル予測を視覚的に評価するツール
    """
    
    def __init__(self, root, images_dir='images', model_path=None, 
                 labels_file=None, n_samples=10, work_dir='pipeline_work'):
        self.root = root
        self.images_dir = images_dir
        self.n_samples = n_samples
        self.work_dir = work_dir
        self.model_path = model_path
        
        # ラベルを読み込む
        self.labels = {}
        self.labels_file = labels_file
        if labels_file and os.path.exists(labels_file):
            with open(labels_file, 'r', encoding='utf-8') as f:
                self.labels = json.load(f)
        
        # モデルを読み込む
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
        
        # サンプル画像を選択
        self.image_files = self._get_sample_images()
        self.current_index = 0
        self.scores = {}
        self.feedback = {}
        
        self._setup_ui()
        
        if self.image_files:
            self._show_current_image()
    
    def _load_model(self, model_path):
        """モデルを読み込む"""
        try:
            from model_v2 import SimplifiedPathModel
            self.model = SimplifiedPathModel()
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded: {model_path}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.model = None
    
    def _get_sample_images(self):
        """ラベル付き画像からランダムサンプル"""
        if self.labels:
            labeled_files = [
                os.path.join(self.images_dir, name) 
                for name in self.labels.keys()
                if os.path.exists(os.path.join(self.images_dir, name))
            ]
            return random.sample(labeled_files, min(self.n_samples, len(labeled_files)))
        else:
            all_images = glob.glob(os.path.join(self.images_dir, "*.jpg"))
            return random.sample(all_images, min(self.n_samples, len(all_images)))
    
    def _setup_ui(self):
        """UIをセットアップ"""
        self.root.title("Model Evaluation Tool")
        self.root.geometry("1200x750")
        
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding=5)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 上部: 画像と予測結果
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左側: 画像
        image_frame = ttk.LabelFrame(top_frame, text="Input Image", padding=5)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        self.image_canvas = tk.Canvas(image_frame, width=400, height=300, bg='gray')
        self.image_canvas.pack()
        
        # 中央: モデル予測
        pred_frame = ttk.LabelFrame(top_frame, text="Model Prediction", padding=10)
        pred_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.pred_var = tk.StringVar(value="")
        self.pred_display = ttk.Label(pred_frame, textvariable=self.pred_var, 
                                       font=('Consolas', 11), justify=tk.LEFT, anchor=tk.NW)
        self.pred_display.pack(fill=tk.BOTH, expand=True)
        
        # 右側: 正解ラベル
        label_frame = ttk.LabelFrame(top_frame, text="Ground Truth (Auto-Label)", padding=10)
        label_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        self.label_var = tk.StringVar(value="")
        self.label_display = ttk.Label(label_frame, textvariable=self.label_var, 
                                        font=('Consolas', 11), justify=tk.LEFT, anchor=tk.NW)
        self.label_display.pack(fill=tk.BOTH, expand=True)
        
        # 比較表示
        compare_frame = ttk.LabelFrame(main_frame, text="Comparison", padding=10)
        compare_frame.pack(fill=tk.X, pady=5)
        
        self.compare_var = tk.StringVar(value="")
        self.compare_display = ttk.Label(compare_frame, textvariable=self.compare_var, 
                                          font=('Consolas', 10), justify=tk.LEFT)
        self.compare_display.pack(fill=tk.X)
        
        # 評価入力
        eval_frame = ttk.LabelFrame(main_frame, text="Your Evaluation", padding=10)
        eval_frame.pack(fill=tk.X, pady=5)
        
        score_row = ttk.Frame(eval_frame)
        score_row.pack(fill=tk.X)
        
        ttk.Label(score_row, text="Score (0=Wrong, 5=Okay, 10=Perfect):", 
                  font=('Arial', 10)).pack(side=tk.LEFT)
        
        self.score_var = tk.DoubleVar(value=5.0)
        self.score_spin = ttk.Spinbox(score_row, from_=0, to=10, increment=0.5,
                                       textvariable=self.score_var, width=5,
                                       font=('Arial', 14))
        self.score_spin.pack(side=tk.LEFT, padx=10)
        
        for val in [0, 2, 4, 5, 6, 8, 10]:
            btn = ttk.Button(score_row, text=str(val), width=3,
                            command=lambda v=val: self.score_var.set(float(v)))
            btn.pack(side=tk.LEFT, padx=2)
        
        feedback_row = ttk.Frame(eval_frame)
        feedback_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(feedback_row, text="Feedback:").pack(side=tk.LEFT)
        self.feedback_entry = ttk.Entry(feedback_row, width=80)
        self.feedback_entry.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
        
        # ナビゲーション
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=10)
        
        self.prev_btn = ttk.Button(nav_frame, text="← Previous", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT)
        
        self.progress_var = tk.StringVar(value="1 / 10")
        ttk.Label(nav_frame, textvariable=self.progress_var,
                  font=('Arial', 12, 'bold')).pack(side=tk.LEFT, padx=20)
        
        self.next_btn = ttk.Button(nav_frame, text="Next →", command=self._next_image)
        self.next_btn.pack(side=tk.LEFT)
        
        self.avg_score_var = tk.StringVar(value="Avg: -")
        ttk.Label(nav_frame, textvariable=self.avg_score_var,
                  font=('Arial', 11)).pack(side=tk.LEFT, padx=20)
        
        self.finish_btn = ttk.Button(nav_frame, text="Finish Evaluation",
                                     command=self._finish_evaluation)
        self.finish_btn.pack(side=tk.RIGHT)
        
        # キーバインド
        self.root.bind('<Left>', lambda e: self._prev_image())
        self.root.bind('<Right>', lambda e: self._next_image())
        self.root.bind('<Return>', lambda e: self._next_image())
        
        for i in range(10):
            self.root.bind(str(i), lambda e, v=i: self.score_var.set(float(v)))
    
    def _predict(self, image_path):
        """モデルで予測"""
        if self.model is None:
            return None
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # 前処理
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_resized = cv2.resize(image_rgb, (160, 120))
            image_tensor = torch.from_numpy(image_resized).float().permute(2, 0, 1) / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            # 予測
            with torch.no_grad():
                output = self.model(image_tensor)
            
            # 結果を整形
            result = {
                'num_paths': int(torch.argmax(output['num_paths'], dim=1).item()) + 1,
                'paths': []
            }
            
            direction_map = ['left', 'straight', 'right']
            stage_map = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']
            
            for i in range(MAX_PATHS):
                path_data = output['paths'][i]
                direction_idx = int(torch.argmax(path_data['direction'], dim=1).item())
                stage_idx = int(torch.argmax(path_data['stage'], dim=1).item())
                valid_idx = int(torch.argmax(path_data['valid'], dim=1).item())
                
                path = {
                    'direction': direction_map[direction_idx],
                    'angle': float(path_data['angle'][0, 0].item()) * 120,  # [batch, 1] -> scalar
                    'stage': stage_map[stage_idx],
                    'distance': float(path_data['distance'][0, 0].item()),  # [batch, 1] -> scalar
                    'valid': valid_idx == 1
                }
                result['paths'].append(path)
            
            return result
            
        except Exception as e:
            print(f"Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _show_current_image(self):
        """現在の画像を表示"""
        if not self.image_files:
            return
        
        img_path = self.image_files[self.current_index]
        img_name = os.path.basename(img_path)
        
        # 画像を表示
        image = cv2.imread(img_path)
        if image is not None:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            pil_image = pil_image.resize((400, 300), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(pil_image)
            self.image_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        
        # モデル予測
        prediction = self._predict(img_path)
        if prediction:
            pred_text = f"Number of Paths: {prediction['num_paths']}\n\n"
            for i, path in enumerate(prediction['paths']):
                if path['valid']:
                    pred_text += f"--- Path {i+1} ---\n"
                    pred_text += f"  Direction: {path['direction']}\n"
                    pred_text += f"  Angle: {path['angle']:.1f}°\n"
                    pred_text += f"  Stage: {path['stage']}\n"
                    pred_text += f"  Distance: {path['distance']:.2f}\n"
        else:
            pred_text = "Model not loaded or prediction failed"
        self.pred_var.set(pred_text)
        
        # 正解ラベル
        if img_name in self.labels:
            label = self.labels[img_name]
            label_text = f"Number of Paths: {label.get('num_paths', '?')}\n\n"
            for i, path in enumerate(label.get('paths', [])):
                if path.get('valid', True):
                    label_text += f"--- Path {i+1} ---\n"
                    label_text += f"  Direction: {path.get('direction', '?')}\n"
                    label_text += f"  Angle: {path.get('angle', 0):.1f}°\n"
                    label_text += f"  Stage: {path.get('stage', '?')}\n"
                    dist = path.get('distance', 0)
                    dist_str = "In curve" if dist < 0 else f"{dist:.2f}"
                    label_text += f"  Distance: {dist_str}\n"
        else:
            label_text = "(No label data)"
        self.label_var.set(label_text)
        
        # 比較
        if prediction and img_name in self.labels:
            label = self.labels[img_name]
            compare_text = self._compare_results(prediction, label)
        else:
            compare_text = ""
        self.compare_var.set(compare_text)
        
        # 前回のスコアを復元
        if img_path in self.scores:
            self.score_var.set(self.scores[img_path])
        else:
            self.score_var.set(5.0)
        
        self.feedback_entry.delete(0, tk.END)
        if img_path in self.feedback:
            self.feedback_entry.insert(0, self.feedback[img_path])
        
        self.progress_var.set(f"{self.current_index + 1} / {len(self.image_files)}")
        self.prev_btn.configure(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.next_btn.configure(
            text="Next →" if self.current_index < len(self.image_files) - 1 else "Finish"
        )
    
    def _compare_results(self, pred, label):
        """予測と正解を比較"""
        results = []
        
        # パス数
        pred_paths = pred['num_paths']
        label_paths = label.get('num_paths', 1)
        match = "✓" if pred_paths == label_paths else "✗"
        results.append(f"Paths: {match} (pred={pred_paths}, truth={label_paths})")
        
        # 各パスの比較
        for i in range(min(len(pred['paths']), len(label.get('paths', [])))):
            p = pred['paths'][i]
            l = label['paths'][i]
            
            if not p['valid'] or not l.get('valid', True):
                continue
            
            dir_match = "✓" if p['direction'] == l.get('direction') else "✗"
            angle_diff = abs(p['angle'] - l.get('angle', 0))
            angle_match = "✓" if angle_diff < 15 else "△" if angle_diff < 30 else "✗"
            stage_match = "✓" if p['stage'] == l.get('stage') else "✗"
            
            results.append(f"Path {i+1}: Dir={dir_match} Angle={angle_match}({angle_diff:.0f}°) Stage={stage_match}")
        
        return "  |  ".join(results)
    
    def _save_current(self):
        if self.image_files:
            img_path = self.image_files[self.current_index]
            score = round(self.score_var.get(), 1)
            self.scores[img_path] = score
            self.feedback[img_path] = self.feedback_entry.get().strip()
            self._update_average()
    
    def _update_average(self):
        if self.scores:
            avg = sum(self.scores.values()) / len(self.scores)
            self.avg_score_var.set(f"Avg: {avg:.1f} / 10")
    
    def _prev_image(self):
        self._save_current()
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current_image()
    
    def _next_image(self):
        self._save_current()
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self._show_current_image()
        else:
            self._finish_evaluation()
    
    def _finish_evaluation(self):
        self._save_current()
        
        if len(self.scores) < len(self.image_files):
            result = messagebox.askyesno(
                "Incomplete",
                f"Evaluated {len(self.scores)} of {len(self.image_files)} images.\n"
                "Finish anyway?"
            )
            if not result:
                return
        
        avg_score = sum(self.scores.values()) / len(self.scores) if self.scores else 0
        
        results = {
            'type': 'model_evaluation',
            'timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'labels_file': self.labels_file,
            'total_images': len(self.image_files),
            'evaluated_images': len(self.scores),
            'average_score': round(avg_score, 1),
            'individual_scores': {
                os.path.basename(k): v for k, v in self.scores.items()
            },
            'feedback': {
                os.path.basename(k): v for k, v in self.feedback.items() if v
            },
            'passed': avg_score >= 7.0
        }
        
        os.makedirs(self.work_dir, exist_ok=True)
        result_file = os.path.join(
            self.work_dir, 
            f"model_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if results['passed']:
            msg = (f"Average Score: {avg_score:.1f} / 10\n\n"
                   f"✓ PASSED! Model is working well.\n"
                   f"Ready for deployment!")
        else:
            msg = (f"Average Score: {avg_score:.1f} / 10\n\n"
                   f"✗ FAILED. Model needs improvement.\n"
                   f"Consider: more training, better labels, or model tuning.")
        
        messagebox.showinfo("Evaluation Complete", msg + f"\n\nSaved to: {result_file}")
        self.root.quit()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Model Evaluation Tool')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--labels', type=str, default=None)
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--work_dir', type=str, default='pipeline_work')
    
    args = parser.parse_args()
    
    # ラベルファイルを探す
    labels_file = args.labels
    if not labels_file:
        alt_paths = [
            os.path.join(args.work_dir, 'labels.json'),
            'labels_v3.json',
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                labels_file = alt
                break
    
    print(f"Model: {args.model}")
    print(f"Labels: {labels_file}")
    
    root = tk.Tk()
    app = ModelEvaluationTool(
        root,
        images_dir=args.images_dir,
        model_path=args.model,
        labels_file=labels_file,
        n_samples=args.samples,
        work_dir=args.work_dir
    )
    root.mainloop()


if __name__ == "__main__":
    main()
