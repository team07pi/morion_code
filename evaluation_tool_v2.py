"""
GUI評価ツール v2
新しい指標に対応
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


# 定数
MAX_PATHS = 3
CURVE_DIRECTIONS = ['left', 'straight', 'right']
CURVE_STAGES = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']


class EvaluationToolV2:
    """
    新しい指標に対応したインタラクティブ評価ツール
    """
    
    def __init__(self, root, images_dir='images', labels_file=None, n_samples=10):
        self.root = root
        self.images_dir = images_dir
        self.n_samples = n_samples
        
        # ラベルを読み込む
        self.labels = {}
        if labels_file and os.path.exists(labels_file):
            with open(labels_file, 'r', encoding='utf-8') as f:
                self.labels = json.load(f)
        
        # サンプル画像を選択
        self.image_files = self._get_sample_images()
        self.current_index = 0
        self.scores = {}
        self.feedback = {}
        
        self._setup_ui()
        
        if self.image_files:
            self._show_current_image()
    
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
        self.root.title("Path Analysis Evaluation Tool v2")
        self.root.geometry("1000x800")
        
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 上部: 画像と予測結果
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill=tk.BOTH, expand=True)
        
        # 画像
        self.image_frame = ttk.LabelFrame(top_frame, text="Image", padding=5)
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.image_label = ttk.Label(self.image_frame)
        self.image_label.pack()
        
        # 予測結果
        self.prediction_frame = ttk.LabelFrame(top_frame, text="Predicted Labels", padding=10)
        self.prediction_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # 進路数
        self.num_paths_var = tk.StringVar(value="Number of Paths: -")
        ttk.Label(self.prediction_frame, textvariable=self.num_paths_var,
                  font=('Consolas', 12, 'bold')).pack(anchor=tk.W, pady=5)
        
        ttk.Separator(self.prediction_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        
        # 各進路の情報
        self.path_frames = []
        self.path_vars = []
        
        for i in range(MAX_PATHS):
            frame = ttk.LabelFrame(self.prediction_frame, text=f"Path {i+1}", padding=5)
            frame.pack(fill=tk.X, pady=5)
            
            vars_dict = {
                'direction': tk.StringVar(value="Direction: -"),
                'angle': tk.StringVar(value="Angle: -"),
                'stage': tk.StringVar(value="Stage: -"),
                'distance': tk.StringVar(value="Distance: -"),
                'valid': tk.StringVar(value="Valid: -"),
            }
            
            for key, var in vars_dict.items():
                ttk.Label(frame, textvariable=var, font=('Consolas', 10)).pack(anchor=tk.W)
            
            self.path_frames.append(frame)
            self.path_vars.append(vars_dict)
        
        # 下部: 評価入力
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.pack(fill=tk.X, pady=10)
        
        # 評価スコア
        score_frame = ttk.LabelFrame(bottom_frame, text="Evaluation (0=Wrong, 5=Okay, 10=Perfect)", padding=10)
        score_frame.pack(fill=tk.X)
        
        score_control = ttk.Frame(score_frame)
        score_control.pack(fill=tk.X)
        
        self.score_var = tk.IntVar(value=5)
        
        ttk.Label(score_control, text="0").pack(side=tk.LEFT)
        self.score_slider = ttk.Scale(score_control, from_=0, to=10,
                                       variable=self.score_var, orient=tk.HORIZONTAL,
                                       length=300)
        self.score_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        ttk.Label(score_control, text="10").pack(side=tk.LEFT)
        
        self.score_display = ttk.Label(score_control, textvariable=self.score_var,
                                       font=('Arial', 16, 'bold'))
        self.score_display.pack(side=tk.LEFT, padx=20)
        
        # クイックボタン
        quick_frame = ttk.Frame(score_frame)
        quick_frame.pack(fill=tk.X, pady=5)
        
        for text, val in [("Wrong (0)", 0), ("Poor (3)", 3), ("Okay (5)", 5), 
                          ("Good (7)", 7), ("Perfect (10)", 10)]:
            btn = ttk.Button(quick_frame, text=text, 
                            command=lambda v=val: self.score_var.set(v))
            btn.pack(side=tk.LEFT, padx=5)
        
        # フィードバック入力
        feedback_frame = ttk.LabelFrame(bottom_frame, text="Feedback (What's wrong?)", padding=5)
        feedback_frame.pack(fill=tk.X, pady=5)
        
        self.feedback_text = tk.Text(feedback_frame, height=2, width=80)
        self.feedback_text.pack(fill=tk.X)
        
        # ナビゲーション
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=10)
        
        self.prev_btn = ttk.Button(nav_frame, text="← Previous", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT)
        
        self.progress_var = tk.StringVar(value="1 / 10")
        ttk.Label(nav_frame, textvariable=self.progress_var,
                  font=('Arial', 12)).pack(side=tk.LEFT, padx=20)
        
        self.next_btn = ttk.Button(nav_frame, text="Next →", command=self._next_image)
        self.next_btn.pack(side=tk.LEFT)
        
        self.finish_btn = ttk.Button(nav_frame, text="Finish Evaluation",
                                     command=self._finish_evaluation)
        self.finish_btn.pack(side=tk.RIGHT)
        
        # 平均スコア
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
        img_name = os.path.basename(img_path)
        
        # 画像を読み込み・表示
        img = Image.open(img_path)
        img = img.resize((400, 300), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.configure(image=self.photo)
        
        self.image_frame.configure(text=f"Image: {img_name}")
        
        # ラベルを表示
        if img_name in self.labels:
            label = self.labels[img_name]
            
            self.num_paths_var.set(f"Number of Paths: {label.get('num_paths', '?')}")
            
            paths = label.get('paths', [])
            for i in range(MAX_PATHS):
                if i < len(paths):
                    path = paths[i]
                    valid = path.get('valid', True)
                    
                    self.path_vars[i]['valid'].set(f"Valid: {'Yes' if valid else 'No'}")
                    
                    if valid:
                        self.path_vars[i]['direction'].set(f"Direction: {path.get('direction', '?')}")
                        self.path_vars[i]['angle'].set(f"Angle: {path.get('angle', 0):.1f}°")
                        self.path_vars[i]['stage'].set(f"Stage: {path.get('stage', '?')}")
                        
                        dist = path.get('distance', 0)
                        dist_str = "In curve" if dist < 0 else f"{dist:.2f}"
                        self.path_vars[i]['distance'].set(f"Distance: {dist_str}")
                        
                        self.path_frames[i].configure(style='TLabelframe')
                    else:
                        self.path_vars[i]['direction'].set("Direction: -")
                        self.path_vars[i]['angle'].set("Angle: -")
                        self.path_vars[i]['stage'].set("Stage: -")
                        self.path_vars[i]['distance'].set("Distance: -")
                else:
                    self.path_vars[i]['valid'].set("Valid: No")
                    self.path_vars[i]['direction'].set("Direction: -")
                    self.path_vars[i]['angle'].set("Angle: -")
                    self.path_vars[i]['stage'].set("Stage: -")
                    self.path_vars[i]['distance'].set("Distance: -")
        else:
            self.num_paths_var.set("Number of Paths: (No label)")
            for i in range(MAX_PATHS):
                for key in self.path_vars[i]:
                    self.path_vars[i][key].set(f"{key}: -")
        
        # 前回のスコア・フィードバックを復元
        if img_path in self.scores:
            self.score_var.set(self.scores[img_path])
        else:
            self.score_var.set(5)
        
        self.feedback_text.delete('1.0', tk.END)
        if img_path in self.feedback:
            self.feedback_text.insert('1.0', self.feedback[img_path])
        
        # プログレス更新
        self.progress_var.set(f"{self.current_index + 1} / {len(self.image_files)}")
        
        # ボタン状態
        self.prev_btn.configure(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.next_btn.configure(
            text="Next →" if self.current_index < len(self.image_files) - 1 else "Finish"
        )
    
    def _save_current(self):
        """現在の評価を保存"""
        if self.image_files:
            img_path = self.image_files[self.current_index]
            self.scores[img_path] = self.score_var.get()
            self.feedback[img_path] = self.feedback_text.get('1.0', tk.END).strip()
            self._update_average()
    
    def _update_average(self):
        """平均スコアを更新"""
        if self.scores:
            avg = sum(self.scores.values()) / len(self.scores)
            self.avg_score_var.set(f"Average Score: {avg:.1f} / 10")
    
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
        """評価を終了"""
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
            'timestamp': datetime.now().isoformat(),
            'total_images': len(self.image_files),
            'evaluated_images': len(self.scores),
            'average_score': avg_score,
            'individual_scores': {
                os.path.basename(k): v for k, v in self.scores.items()
            },
            'feedback': {
                os.path.basename(k): v for k, v in self.feedback.items() if v
            },
            'recommendation': self._get_recommendation(avg_score)
        }
        
        result_file = f"evaluation_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        messagebox.showinfo(
            "Evaluation Complete",
            f"Average Score: {avg_score:.1f} / 10\n\n"
            f"Recommendation: {results['recommendation']}\n\n"
            f"Results saved to: {result_file}"
        )
        
        self.root.quit()
    
    def _get_recommendation(self, score):
        if score >= 8:
            return "Excellent! Model is ready for use."
        elif score >= 6:
            return "Good. Consider minor tuning."
        elif score >= 4:
            return "Acceptable. More training recommended."
        else:
            return "Poor. Significant improvements needed."


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluation Tool v2')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--labels', type=str, default='labels_v2.json')
    parser.add_argument('--samples', type=int, default=10)
    
    args = parser.parse_args()
    
    # ラベルファイルを探す
    labels_file = args.labels
    if not os.path.exists(labels_file):
        # 他の場所も探す
        alt_paths = [
            'unsupervised_work/labels/labels_v2.json',
            'unsupervised_work/labels/labels_auto.json',
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                labels_file = alt
                break
    
    if os.path.exists(labels_file):
        print(f"Using labels: {labels_file}")
    else:
        print("No labels file found. Evaluation will show images only.")
        labels_file = None
    
    root = tk.Tk()
    app = EvaluationToolV2(
        root,
        images_dir=args.images_dir,
        labels_file=labels_file,
        n_samples=args.samples
    )
    root.mainloop()


if __name__ == "__main__":
    main()
