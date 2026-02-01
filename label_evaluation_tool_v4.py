"""
ラベル評価ツール v4対応版
auto_labeler_v4で生成したラベルを視覚的に評価

レイアウト:
- 左2/3: 2x2グリッド（3つの画像 + デバッグ情報）
- 右1/3: ラベル情報
- 下部: 評価入力

使用方法:
  python label_evaluation_tool_v4.py [--labels_file LABELS.json] [--images_dir DIR]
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

# auto_labeler_v4をインポート
from auto_labeler_v4 import AutoLabelerV4

# 定数
MAX_PATHS = 3


class LabelEvaluationToolV4:
    """
    ラベルデータを視覚的に評価するツール (v4対応)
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
        
        # 自動ラベラー
        self.labeler = AutoLabelerV4()
        
        # サンプル画像を選択
        self.image_files = self._get_sample_images()
        self.current_index = 0
        self.scores = {}
        self.feedback = {}
        
        # 問題画像リスト
        self.problem_images = ['4799_cam_image_array_.jpg', '1130_cam_image_array_.jpg', '4578_cam_image_array_.jpg']
        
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
        """UIをセットアップ - 前のバージョンと同じレイアウト"""
        self.root.title("Label Evaluation Tool v4 - Visual Debug")
        self.root.geometry("1300x850")
        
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
        
        self.debug_text = tk.Text(debug_frame, font=('Consolas', 9), width=45, height=16)
        self.debug_text.pack(fill=tk.BOTH, expand=True)
        
        # === 右側: ラベル情報（幅を固定して2:1比率に） ===
        right_panel = ttk.Frame(top_frame, width=380)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right_panel.pack_propagate(False)
        
        # ラベル表示
        label_frame = ttk.LabelFrame(right_panel, text="Auto-Generated Labels (v4)", padding=10)
        label_frame.pack(fill=tk.X, pady=5)
        
        self.label_var = tk.StringVar(value="")
        self.label_display = ttk.Label(label_frame, textvariable=self.label_var, 
                                        font=('Consolas', 11), justify=tk.LEFT, anchor=tk.NW)
        self.label_display.pack(fill=tk.BOTH, expand=True)
        
        # 進路詳細
        paths_frame = ttk.LabelFrame(right_panel, text="Path Details", padding=10)
        paths_frame.pack(fill=tk.X, pady=5)
        
        self.paths_text = tk.Text(paths_frame, font=('Consolas', 9), width=40, height=8)
        self.paths_text.pack(fill=tk.X)
        
        # 問題画像ショートカット
        problem_frame = ttk.LabelFrame(right_panel, text="Problem Images (v3 issues)", padding=5)
        problem_frame.pack(fill=tk.X, pady=5)
        
        for img_name in self.problem_images:
            btn = ttk.Button(problem_frame, text=img_name[:25], 
                            command=lambda n=img_name: self._goto_image(n))
            btn.pack(fill=tk.X, pady=2)
        
        # 下部: 評価入力
        eval_frame = ttk.LabelFrame(main_frame, text="Your Evaluation", padding=10)
        eval_frame.pack(fill=tk.X, pady=5)
        
        # スコア（0-10）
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
        
        # キーボードバインド（左右矢印は無効、Enter=次、Esc=前）
        self.root.bind('<Return>', lambda e: self._next_image())
        self.root.bind('<Escape>', lambda e: self._prev_image())
    
    def _show_current_image(self):
        """現在の画像を表示"""
        if not self.image_files:
            return
        
        img_path = self.image_files[self.current_index]
        img_name = os.path.basename(img_path)
        
        # 画像読み込み
        cv_image = cv2.imread(img_path)
        if cv_image is None:
            return
        
        height, width = cv_image.shape[:2]
        
        # ラベルを取得または生成
        if img_name in self.labels:
            label = self.labels[img_name]
        else:
            label = self.labeler.analyze_image(cv_image)
            if label:
                self.labels[img_name] = label
        
        if label is None:
            return
        
        # 壁検出
        red_mask = self.labeler.detect_red_walls(cv_image)
        roi_mask, roi_top = self.labeler.apply_roi(red_mask, height)
        
        # 壁追跡データ
        wall_data = self.labeler.track_walls_across_rows(roi_mask, height, width, roi_top)
        
        # 各キャンバスを更新
        self._draw_original_with_roi(cv_image, roi_top)
        self._draw_wall_and_path(cv_image, red_mask, wall_data, label, roi_top)
        self._draw_curve_analysis(cv_image, wall_data, label, roi_top)
        self._update_debug_info(wall_data, roi_mask, height, width, img_name)
        self._update_label_display(label, img_name)
        
        # 進捗更新
        self.progress_var.set(f"{self.current_index + 1} / {len(self.image_files)}")
        
        # 既存の評価があれば読み込み
        if img_name in self.scores:
            self.score_var.set(self.scores[img_name])
        else:
            self.score_var.set(5.0)
        
        if img_name in self.feedback:
            self.feedback_entry.delete(0, tk.END)
            self.feedback_entry.insert(0, self.feedback[img_name])
        else:
            self.feedback_entry.delete(0, tk.END)
        
        # 平均スコア更新
        self._update_avg_score()
    
    def _draw_original_with_roi(self, cv_image, roi_top):
        """元画像 + ROIラインを描画"""
        display = cv_image.copy()
        cv2.line(display, (0, roi_top), (display.shape[1], roi_top), (0, 255, 0), 2)
        cv2.putText(display, "ROI", (5, roi_top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        self._display_on_canvas(self.left_canvas, display, 360, 270)
    
    def _draw_wall_and_path(self, cv_image, red_mask, wall_data, label, roi_top):
        """壁検出と進路を描画"""
        display = cv_image.copy()
        height, width = display.shape[:2]
        
        # 壁を赤くハイライト
        overlay = display.copy()
        overlay[red_mask > 0] = [0, 0, 255]
        display = cv2.addWeighted(overlay, 0.5, display, 0.5, 0)
        
        # ROIライン
        cv2.line(display, (0, roi_top), (width, roi_top), (0, 255, 0), 1)
        
        # 壁の追跡ラインを描画
        rows = wall_data['rows']
        for i in range(len(rows) - 1):
            y1, y2 = int(rows[i]), int(rows[i+1])
            l1, l2 = int(wall_data['left_wall'][i]), int(wall_data['left_wall'][i+1])
            r1, r2 = int(wall_data['right_wall'][i]), int(wall_data['right_wall'][i+1])
            
            # 左壁（あれば青、なければ黄色点線）
            if wall_data['has_left_wall'][i]:
                cv2.line(display, (l1, y1), (l2, y2), (255, 100, 0), 2)
            else:
                cv2.line(display, (l1, y1), (l2, y2), (0, 255, 255), 1)
            
            # 右壁（あれば緑、なければ黄色点線）
            if wall_data['has_right_wall'][i]:
                cv2.line(display, (r1, y1), (r2, y2), (0, 200, 0), 2)
            else:
                cv2.line(display, (r1, y1), (r2, y2), (0, 255, 255), 1)
        
        # 進路中心を描画
        for path in label['paths']:
            if path['valid']:
                center = int(path.get('center', width / 2))
                cv2.line(display, (center, roi_top), (center, height), (0, 255, 255), 2)
        
        self._display_on_canvas(self.center_canvas, display, 360, 270)
    
    def _draw_curve_analysis(self, cv_image, wall_data, label, roi_top):
        """カーブ分析の可視化"""
        display = cv_image.copy()
        height, width = display.shape[:2]
        
        # ROIライン
        cv2.line(display, (0, roi_top), (width, roi_top), (0, 255, 0), 1)
        
        # 進路の幅を可視化
        rows = wall_data['rows']
        for i in range(len(rows)):
            y = int(rows[i])
            left = int(wall_data['left_wall'][i])
            right = int(wall_data['right_wall'][i])
            
            # 進路の幅を半透明で表示
            cv2.rectangle(display, (left, y-2), (right, y+2), (255, 200, 0), -1)
        
        # 中心線
        centers = [(wall_data['left_wall'][i] + wall_data['right_wall'][i]) / 2 
                   for i in range(len(rows))]
        for i in range(len(rows) - 1):
            y1, y2 = int(rows[i]), int(rows[i+1])
            c1, c2 = int(centers[i]), int(centers[i+1])
            cv2.line(display, (c1, y1), (c2, y2), (255, 0, 255), 2)
        
        # 方向を矢印で表示
        for path in label['paths']:
            if path['valid']:
                center = int(path.get('center', width / 2))
                direction = path['direction']
                angle = path['angle']
                
                # 矢印
                arrow_len = 50
                arrow_y = height - 40
                
                if direction == 'left':
                    end_x = center - int(arrow_len * np.sin(np.radians(angle)))
                    end_y = arrow_y - int(arrow_len * np.cos(np.radians(angle)))
                    cv2.arrowedLine(display, (center, arrow_y), (end_x, end_y), (0, 0, 255), 3)
                elif direction == 'right':
                    end_x = center + int(arrow_len * np.sin(np.radians(angle)))
                    end_y = arrow_y - int(arrow_len * np.cos(np.radians(angle)))
                    cv2.arrowedLine(display, (center, arrow_y), (end_x, end_y), (0, 0, 255), 3)
                else:
                    cv2.arrowedLine(display, (center, arrow_y), (center, arrow_y - arrow_len), (0, 255, 0), 3)
                
                # 角度テキスト
                cv2.putText(display, f"{direction} {angle:.0f}deg", 
                           (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                break
        
        self._display_on_canvas(self.right_canvas, display, 360, 270)
    
    def _display_on_canvas(self, canvas, cv_image, target_width, target_height):
        """OpenCV画像をTkinterキャンバスに表示"""
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        pil_image = pil_image.resize((target_width, target_height), Image.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_image)
        canvas.delete("all")
        canvas.create_image(target_width // 2, target_height // 2, image=photo)
        canvas.image = photo  # 参照を保持
    
    def _update_debug_info(self, wall_data, roi_mask, height, width, img_name):
        """デバッグ情報を更新"""
        self.debug_text.delete(1.0, tk.END)
        
        self.debug_text.insert(tk.END, f"File: {img_name}\n")
        self.debug_text.insert(tk.END, f"Image size: {width}x{height}\n")
        self.debug_text.insert(tk.END, f"ROI rows: {len(wall_data['rows'])}\n\n")
        
        self.debug_text.insert(tk.END, "Wall tracking per row:\n")
        self.debug_text.insert(tk.END, "  y    [L|R]  left-right  (walls)\n")
        self.debug_text.insert(tk.END, "-" * 38 + "\n")
        
        for i, row in enumerate(wall_data['rows']):
            left = wall_data['left_wall'][i]
            right = wall_data['right_wall'][i]
            has_l = "L" if wall_data['has_left_wall'][i] else "-"
            has_r = "R" if wall_data['has_right_wall'][i] else "-"
            wc = wall_data['wall_count'][i]
            path_width = right - left
            self.debug_text.insert(tk.END, f"  {row:3.0f}  [{has_l}|{has_r}]  {left:3.0f}-{right:3.0f}  w={path_width:.0f}\n")
        
        # 統計
        total_red = np.sum(roi_mask > 0)
        self.debug_text.insert(tk.END, f"\nRed pixels in ROI: {total_red}\n")
        
        # 壁検出率
        has_walls = [l or r for l, r in zip(wall_data['has_left_wall'], wall_data['has_right_wall'])]
        wall_ratio = sum(has_walls) / len(has_walls) * 100 if has_walls else 0
        self.debug_text.insert(tk.END, f"Wall detection rate: {wall_ratio:.0f}%\n")
    
    def _update_label_display(self, label, img_name):
        """ラベル表示を更新"""
        lines = []
        lines.append(f"=== {img_name} ===\n")
        lines.append(f"num_paths: {label['num_paths']}")
        lines.append(f"confidence: {label.get('confidence', 0):.2f}\n")
        
        for i, path in enumerate(label['paths']):
            if path['valid']:
                lines.append(f"--- Path {i+1} ---")
                lines.append(f"  direction: {path['direction']}")
                lines.append(f"  angle: {path['angle']:.1f}°")
                lines.append(f"  stage: {path['stage']}")
                lines.append(f"  distance: {path['distance']:.2f}")
        
        self.label_var.set("\n".join(lines))
        
        # 進路詳細
        self.paths_text.delete(1.0, tk.END)
        for i, path in enumerate(label['paths']):
            if path['valid']:
                self.paths_text.insert(tk.END, f"Path {i+1}:\n")
                self.paths_text.insert(tk.END, f"  center: {path.get('center', 0):.0f}\n")
                self.paths_text.insert(tk.END, f"  width: {path.get('width', 0):.0f}\n")
                self.paths_text.insert(tk.END, f"  has_left_wall: {path.get('has_left_wall', '?')}\n")
                self.paths_text.insert(tk.END, f"  has_right_wall: {path.get('has_right_wall', '?')}\n\n")
    
    def _prev_image(self):
        """前の画像へ"""
        self._save_current_evaluation()
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current_image()
    
    def _next_image(self):
        """次の画像へ"""
        self._save_current_evaluation()
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self._show_current_image()
    
    def _goto_image(self, img_name):
        """特定の画像に移動"""
        img_path = os.path.join(self.images_dir, img_name)
        if img_path in self.image_files:
            self._save_current_evaluation()
            self.current_index = self.image_files.index(img_path)
            self._show_current_image()
        elif os.path.exists(img_path):
            # リストになければ追加
            self._save_current_evaluation()
            self.image_files.append(img_path)
            self.current_index = len(self.image_files) - 1
            self._show_current_image()
        else:
            messagebox.showinfo("Not Found", f"Image {img_name} not found")
    
    def _save_current_evaluation(self):
        """現在の評価を保存"""
        if not self.image_files:
            return
        img_name = os.path.basename(self.image_files[self.current_index])
        self.scores[img_name] = self.score_var.get()
        self.feedback[img_name] = self.feedback_entry.get().strip()
    
    def _update_avg_score(self):
        """平均スコアを更新"""
        if self.scores:
            avg = sum(self.scores.values()) / len(self.scores)
            self.avg_score_var.set(f"Avg: {avg:.1f} ({len(self.scores)} evaluated)")
        else:
            self.avg_score_var.set("Avg: -")
    
    def _finish_evaluation(self):
        """評価を終了して保存"""
        self._save_current_evaluation()
        
        if not self.scores:
            messagebox.showinfo("No Data", "No evaluations to save.")
            return
        
        # 結果を集計
        avg_score = sum(self.scores.values()) / len(self.scores)
        passed = avg_score >= 7.0
        
        # 保存
        os.makedirs(self.work_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = os.path.join(self.work_dir, f'label_eval_v4_{timestamp}.json')
        
        result = {
            'timestamp': timestamp,
            'version': 'v4',
            'n_samples': len(self.scores),
            'avg_score': avg_score,
            'passed': passed,
            'evaluations': {
                name: {
                    'score': self.scores[name],
                    'feedback': self.feedback.get(name, ''),
                    'label': self.labels.get(name, {})
                }
                for name in self.scores
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        status = "PASS ✓" if passed else "FAIL ✗"
        msg = f"Saved to: {filename}\n\nAverage Score: {avg_score:.1f}/10\nResult: {status}"
        messagebox.showinfo("Evaluation Complete", msg)
        
        print(f"\n=== Evaluation Complete ===")
        print(f"Average Score: {avg_score:.1f}/10")
        print(f"Result: {status}")
        print(f"Saved to: {filename}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Label Evaluation Tool v4')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--labels_file', type=str, default=None)
    parser.add_argument('--samples', type=int, default=15)
    
    args = parser.parse_args()
    
    root = tk.Tk()
    tool = LabelEvaluationToolV4(root, 
                                  images_dir=args.images_dir, 
                                  labels_file=args.labels_file,
                                  n_samples=args.samples)
    root.mainloop()


if __name__ == "__main__":
    main()
