"""
ラベル評価ツール
自動生成されたラベルデータを視覚的に確認・評価するGUIツール

表示内容:
- 元画像
- 検出された壁（赤マスク）
- ROI範囲
- 検出された進路
- 壁の傾き（角度計算の根拠）
- 自動生成されたラベル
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

# 定数
MAX_PATHS = 3


class LabelEvaluationTool:
    """
    ラベルデータを視覚的に評価するツール
    """
    
    def __init__(self, root, images_dir='images', labels_file=None, 
                 n_samples=10, work_dir='pipeline_work'):
        self.root = root
        self.images_dir = images_dir
        self.n_samples = n_samples
        self.work_dir = work_dir
        
        # ラベルを読み込む
        self.labels = {}
        self.labels_file = labels_file
        if labels_file and os.path.exists(labels_file):
            with open(labels_file, 'r', encoding='utf-8') as f:
                self.labels = json.load(f)
        
        # 自動ラベラーをインポート
        from auto_labeler_v3 import AutoLabelerV3
        self.labeler = AutoLabelerV3()
        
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
        self.root.title("Label Evaluation Tool - Visual Debug")
        self.root.geometry("1300x800")
        
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding=5)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 上部: 画像エリア（左2/3）とラベル情報（右1/3）
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill=tk.BOTH, expand=True)
        
        # === 左側: 画像エリア（2x2グリッド、3つ画像+1つデバッグ） ===
        image_frame = ttk.Frame(top_frame)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 上段
        top_row = ttk.Frame(image_frame)
        top_row.pack(fill=tk.X, pady=3)
        
        # 左上: 元画像 + ROI
        self.left_frame = ttk.LabelFrame(top_row, text="Original + ROI", padding=3)
        self.left_frame.pack(side=tk.LEFT, padx=3)
        self.left_canvas = tk.Canvas(self.left_frame, width=360, height=270, bg='gray')
        self.left_canvas.pack()
        
        # 右上: 壁検出 + 進路
        self.center_frame = ttk.LabelFrame(top_row, text="Wall & Path Detection", padding=3)
        self.center_frame.pack(side=tk.LEFT, padx=3)
        self.center_canvas = tk.Canvas(self.center_frame, width=360, height=270, bg='gray')
        self.center_canvas.pack()
        
        # 下段
        bottom_row = ttk.Frame(image_frame)
        bottom_row.pack(fill=tk.X, pady=3)
        
        # 左下: 角度・方向の可視化
        self.right_frame = ttk.LabelFrame(bottom_row, text="Curve Analysis", padding=3)
        self.right_frame.pack(side=tk.LEFT, padx=3)
        self.right_canvas = tk.Canvas(self.right_frame, width=360, height=270, bg='gray')
        self.right_canvas.pack()
        
        # 右下: デバッグ情報
        debug_frame = ttk.LabelFrame(bottom_row, text="Detection Debug Info", padding=8)
        debug_frame.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        
        self.debug_var = tk.StringVar(value="")
        self.debug_display = ttk.Label(debug_frame, textvariable=self.debug_var,
                                        font=('Consolas', 10), justify=tk.LEFT, anchor=tk.NW)
        self.debug_display.pack(fill=tk.BOTH, expand=True)
        
        # === 右側: ラベル情報のみ（幅を固定して2:1比率に） ===
        label_frame = ttk.LabelFrame(top_frame, text="Auto-Generated Labels", padding=10, width=380)
        label_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        label_frame.pack_propagate(False)  # 固定幅を維持
        
        self.label_var = tk.StringVar(value="")
        self.label_display = ttk.Label(label_frame, textvariable=self.label_var, 
                                        font=('Consolas', 11), justify=tk.LEFT, anchor=tk.NW)
        self.label_display.pack(fill=tk.BOTH, expand=True)
        
        # 下部: 評価入力
        eval_frame = ttk.LabelFrame(main_frame, text="Your Evaluation", padding=10)
        eval_frame.pack(fill=tk.X, pady=5)
        
        # スコア（0-10、整数または0.5刻み）
        score_row = ttk.Frame(eval_frame)
        score_row.pack(fill=tk.X)
        
        ttk.Label(score_row, text="Score (0=Wrong, 5=Okay, 10=Perfect):", 
                  font=('Arial', 10)).pack(side=tk.LEFT)
        
        self.score_var = tk.DoubleVar(value=5.0)
        
        # スピンボックス（0.5刻み）
        self.score_spin = ttk.Spinbox(score_row, from_=0, to=10, increment=0.5,
                                       textvariable=self.score_var, width=5,
                                       font=('Arial', 14))
        self.score_spin.pack(side=tk.LEFT, padx=10)
        
        # クイックボタン
        for val in [0, 2, 4, 5, 6, 8, 10]:
            btn = ttk.Button(score_row, text=str(val), width=3,
                            command=lambda v=val: self.score_var.set(float(v)))
            btn.pack(side=tk.LEFT, padx=2)
        
        # フィードバック
        feedback_row = ttk.Frame(eval_frame)
        feedback_row.pack(fill=tk.X, pady=5)
        
        ttk.Label(feedback_row, text="What's wrong?").pack(side=tk.LEFT)
        self.feedback_entry = ttk.Entry(feedback_row, width=80)
        self.feedback_entry.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
        
        # ナビゲーション
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=10)
        
        self.prev_btn = ttk.Button(nav_frame, text="← Previous (Left)", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT)
        
        self.progress_var = tk.StringVar(value="1 / 10")
        ttk.Label(nav_frame, textvariable=self.progress_var,
                  font=('Arial', 12, 'bold')).pack(side=tk.LEFT, padx=20)
        
        self.next_btn = ttk.Button(nav_frame, text="Next (Right) →", command=self._next_image)
        self.next_btn.pack(side=tk.LEFT)
        
        ttk.Separator(nav_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=20, fill=tk.Y)
        
        self.avg_score_var = tk.StringVar(value="Avg: -")
        ttk.Label(nav_frame, textvariable=self.avg_score_var,
                  font=('Arial', 11)).pack(side=tk.LEFT, padx=10)
        
        self.finish_btn = ttk.Button(nav_frame, text="Finish Evaluation",
                                     command=self._finish_evaluation)
        self.finish_btn.pack(side=tk.RIGHT)
        
        # キーボードバインド
        self.root.bind('<Left>', lambda e: self._prev_image())
        self.root.bind('<Right>', lambda e: self._next_image())
        self.root.bind('<Return>', lambda e: self._next_image())
        
        for i in range(10):
            self.root.bind(str(i), lambda e, v=i: self.score_var.set(float(v)))
    
    def _create_debug_images(self, image_path):
        """デバッグ用の画像を生成"""
        image = cv2.imread(image_path)
        if image is None:
            return None, None, None
        
        height, width = image.shape[:2]
        
        # 壁検出
        red_mask = self.labeler.detect_red_walls(image)
        roi_mask, roi_top = self.labeler.apply_roi(red_mask, height)
        
        # === 左画像: 元画像 + ROI ===
        left_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cv2.line(left_img, (0, roi_top), (width, roi_top), (255, 255, 0), 2)
        cv2.putText(left_img, f"ROI: {int(self.labeler.config['roi_top_ratio']*100)}% cut", 
                   (5, roi_top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # === 中央画像: 壁検出 + 進路 ===
        center_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        
        # 壁を赤でオーバーレイ
        wall_overlay = center_img.copy()
        wall_overlay[roi_mask > 0] = [255, 100, 100]
        center_img = cv2.addWeighted(center_img, 0.6, wall_overlay, 0.4, 0)
        
        # 複数行での進路を表示
        rows_to_show = np.linspace(roi_top + 5, height - 5, 6).astype(int)
        colors = [(0, 255, 0), (0, 200, 255), (255, 200, 0)]
        
        for row_idx in rows_to_show:
            paths = self.labeler.find_paths(roi_mask, row_idx, width)
            for i, path in enumerate(paths[:MAX_PATHS]):
                color = colors[i % len(colors)]
                left = int(path['center'] - path['width'] / 2)
                right = int(path['center'] + path['width'] / 2)
                cv2.line(center_img, (left, row_idx), (right, row_idx), color, 3)
                cv2.circle(center_img, (int(path['center']), row_idx), 4, color, -1)
        
        cv2.line(center_img, (0, roi_top), (width, roi_top), (255, 255, 0), 1)
        
        # === 右画像: 角度分析 ===
        right_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
        
        # 壁の中心点を追跡
        rows = np.linspace(roi_top + 5, height - 5, self.labeler.config['analysis_rows']).astype(int)
        
        left_points = []
        right_points = []
        center_points = []
        
        for row_idx in rows:
            walls = self.labeler.find_wall_positions(roi_mask, row_idx)
            if walls:
                left_wall_end = walls[0][1]
                right_wall_start = walls[-1][0]
                
                left_points.append((left_wall_end, row_idx))
                right_points.append((right_wall_start, row_idx))
                center_points.append(((left_wall_end + right_wall_start) // 2, row_idx))
                
                # 壁の位置を表示
                cv2.circle(right_img, (left_wall_end, row_idx), 4, (255, 0, 0), -1)
                cv2.circle(right_img, (right_wall_start, row_idx), 4, (0, 0, 255), -1)
        
        # 中心線を描画
        if len(center_points) >= 2:
            for i in range(len(center_points) - 1):
                cv2.line(right_img, center_points[i], center_points[i+1], (0, 255, 0), 2)
            
            # 角度を表示
            dx = center_points[-1][0] - center_points[0][0]
            dy = center_points[0][1] - center_points[-1][1]
            if dy > 0:
                angle = np.degrees(np.arctan2(dx, dy))
                cv2.putText(right_img, f"Angle: {angle:.1f} deg", (5, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 左右壁の線も描画
        if len(left_points) >= 2:
            for i in range(len(left_points) - 1):
                cv2.line(right_img, left_points[i], left_points[i+1], (255, 100, 100), 1)
        if len(right_points) >= 2:
            for i in range(len(right_points) - 1):
                cv2.line(right_img, right_points[i], right_points[i+1], (100, 100, 255), 1)
        
        cv2.line(right_img, (0, roi_top), (width, roi_top), (255, 255, 0), 1)
        cv2.line(right_img, (width//2, roi_top), (width//2, height), (128, 128, 128), 1)
        
        return left_img, center_img, right_img
    
    def _show_current_image(self):
        """現在の画像を表示"""
        if not self.image_files:
            return
        
        img_path = self.image_files[self.current_index]
        img_name = os.path.basename(img_path)
        
        # デバッグ画像を生成
        left_img, center_img, right_img = self._create_debug_images(img_path)
        
        if left_img is not None:
            # 画像をリサイズして表示（2x2グリッド用サイズ - 大きめ）
            display_size = (360, 270)
            
            # 左上キャンバス (Original + ROI)
            left_pil = Image.fromarray(left_img)
            left_pil = left_pil.resize(display_size, Image.Resampling.LANCZOS)
            self.left_photo = ImageTk.PhotoImage(left_pil)
            self.left_canvas.create_image(0, 0, anchor=tk.NW, image=self.left_photo)
            
            # 右上キャンバス (Wall & Path Detection)
            center_pil = Image.fromarray(center_img)
            center_pil = center_pil.resize(display_size, Image.Resampling.LANCZOS)
            self.center_photo = ImageTk.PhotoImage(center_pil)
            self.center_canvas.create_image(0, 0, anchor=tk.NW, image=self.center_photo)
            
            # 左下キャンバス (Curve Analysis)
            right_pil = Image.fromarray(right_img)
            right_pil = right_pil.resize(display_size, Image.Resampling.LANCZOS)
            self.right_photo = ImageTk.PhotoImage(right_pil)
            self.right_canvas.create_image(0, 0, anchor=tk.NW, image=self.right_photo)
        
        # ラベル情報を表示（右側パネル）
        if img_name in self.labels:
            label = self.labels[img_name]
            text = f"File: {img_name}\n"
            text += f"Number of Paths: {label.get('num_paths', '?')}\n"
            text += f"Confidence: {label.get('confidence', 0):.0%}\n\n"
            
            for i, path in enumerate(label.get('paths', [])):
                if path.get('valid', True):
                    text += f"--- Path {i+1} ---\n"
                    text += f"  Direction: {path.get('direction', '?')}\n"
                    text += f"  Angle: {path.get('angle', 0):.1f}°\n"
                    text += f"  Stage: {path.get('stage', '?')}\n"
                    dist = path.get('distance', 0)
                    dist_str = "In curve" if dist < 0 else f"{dist:.2f}"
                    text += f"  Distance: {dist_str}\n"
        else:
            text = f"File: {img_name}\n(No label data)"
        
        self.label_var.set(text)
        
        # デバッグ情報（Labelに全文表示）
        # 検出情報を計算
        image = cv2.imread(img_path)
        if image is not None:
            height, width = image.shape[:2]
            red_mask = self.labeler.detect_red_walls(image)
            roi_mask, roi_top = self.labeler.apply_roi(red_mask, height)
            
            red_pixels = np.sum(red_mask > 0)
            roi_red_pixels = np.sum(roi_mask > 0)
            
            bottom_paths = self.labeler.find_paths(roi_mask, height - 10, width)
            
            debug_text = f"Image Size: {width}x{height}\n"
            debug_text += f"ROI Top: {roi_top} ({self.labeler.config['roi_top_ratio']*100:.0f}%)\n"
            debug_text += f"Red Pixels (total): {red_pixels}\n"
            debug_text += f"Red Pixels (ROI): {roi_red_pixels}\n"
            debug_text += f"Paths at bottom: {len(bottom_paths)}\n\n"
            
            for i, path in enumerate(bottom_paths[:3]):
                debug_text += f"Path {i+1}: center={path['center']:.0f}, width={path['width']:.0f}\n"
            
            self.debug_var.set(debug_text)
        else:
            self.debug_var.set("Failed to load image")
        
        # 前回のスコア・フィードバックを復元
        if img_path in self.scores:
            self.score_var.set(self.scores[img_path])
        else:
            self.score_var.set(5.0)
        
        self.feedback_entry.delete(0, tk.END)
        if img_path in self.feedback:
            self.feedback_entry.insert(0, self.feedback[img_path])
        
        # プログレス更新
        self.progress_var.set(f"{self.current_index + 1} / {len(self.image_files)}")
        
        # ボタン状態
        self.prev_btn.configure(state=tk.NORMAL if self.current_index > 0 else tk.DISABLED)
        self.next_btn.configure(
            text="Next →" if self.current_index < len(self.image_files) - 1 else "Finish"
        )
        
        # タイトル更新
        self.left_frame.configure(text=f"Original + ROI: {img_name}")
    
    def _save_current(self):
        """現在の評価を保存"""
        if self.image_files:
            img_path = self.image_files[self.current_index]
            # スコアを小数点1位に丸める
            score = round(self.score_var.get(), 1)
            self.scores[img_path] = score
            self.feedback[img_path] = self.feedback_entry.get().strip()
            self._update_average()
    
    def _update_average(self):
        """平均スコアを更新"""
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
            'type': 'label_evaluation',
            'timestamp': datetime.now().isoformat(),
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
            'recommendation': self._get_recommendation(avg_score),
            'passed': avg_score >= 7.0
        }
        
        os.makedirs(self.work_dir, exist_ok=True)
        result_file = os.path.join(
            self.work_dir, 
            f"label_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if results['passed']:
            msg = (f"Average Score: {avg_score:.1f} / 10\n\n"
                   f"✓ PASSED! Labels are good enough.\n"
                   f"You can proceed to model training.\n\n"
                   f"Next: python pipeline_v2.py train")
        else:
            msg = (f"Average Score: {avg_score:.1f} / 10\n\n"
                   f"✗ FAILED. Labels need improvement.\n"
                   f"Adjust labeling parameters and re-run.\n\n"
                   f"Next: python pipeline_v2.py label --roi_top 0.25")
        
        messagebox.showinfo("Evaluation Complete", msg + f"\n\nSaved to: {result_file}")
        
        self.root.quit()
    
    def _get_recommendation(self, score):
        if score >= 8:
            return "Excellent! Labels are accurate."
        elif score >= 6:
            return "Good. Minor adjustments may help."
        elif score >= 4:
            return "Acceptable. Consider re-labeling."
        else:
            return "Poor. Re-labeling required."


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Label Evaluation Tool')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--labels', type=str, default='labels_v3.json')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--work_dir', type=str, default='pipeline_work')
    
    args = parser.parse_args()
    
    # ラベルファイルを探す
    labels_file = args.labels
    if not os.path.exists(labels_file):
        alt_paths = [
            os.path.join(args.work_dir, 'labels.json'),
            'labels_v3.json',
            'labels_v2.json',
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                labels_file = alt
                break
    
    if os.path.exists(labels_file):
        print(f"Using labels: {labels_file}")
    else:
        print("No labels file found.")
        labels_file = None
    
    root = tk.Tk()
    app = LabelEvaluationTool(
        root,
        images_dir=args.images_dir,
        labels_file=labels_file,
        n_samples=args.samples,
        work_dir=args.work_dir
    )
    root.mainloop()


if __name__ == "__main__":
    main()
