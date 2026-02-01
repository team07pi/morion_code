"""
ラベル評価ツール v3
auto_labeler_v3.pyの出力を評価するためのGUIツール
"""

import os
import sys
import json
import random
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

# auto_labeler_v3をインポート
from auto_labeler_v3 import AutoLabelerV3


class LabelEvaluationToolV3:
    def __init__(self, images_dir="images", num_samples=15):
        self.images_dir = images_dir
        self.num_samples = num_samples
        self.labeler = AutoLabelerV3()
        
        # 評価結果
        self.evaluations = []
        self.current_idx = 0
        
        # 画像リストを取得
        self.image_files = self._get_random_samples()
        
        # GUI初期化
        self.root = tk.Tk()
        self.root.title("Label Evaluation Tool v3 (AutoLabelerV3)")
        self.root.geometry("1400x900")
        
        self._setup_ui()
        self._load_current_image()
    
    def _get_random_samples(self):
        """ランダムに画像をサンプリング"""
        all_images = list(Path(self.images_dir).glob("*.jpg"))
        if len(all_images) < self.num_samples:
            return all_images
        return random.sample(all_images, self.num_samples)
    
    def _setup_ui(self):
        """UIを構築"""
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左側: 画像表示エリア (2x2グリッド)
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 2x2グリッドフレーム
        grid_frame = ttk.Frame(left_frame)
        grid_frame.pack(fill=tk.BOTH, expand=True)
        
        # 画像表示用キャンバス（2x2）
        self.canvas_original = tk.Canvas(grid_frame, width=400, height=300, bg='gray20')
        self.canvas_original.grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(grid_frame, text="オリジナル画像").grid(row=0, column=0, sticky='n')
        
        self.canvas_walls = tk.Canvas(grid_frame, width=400, height=300, bg='gray20')
        self.canvas_walls.grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(grid_frame, text="壁検出（赤）").grid(row=0, column=1, sticky='n')
        
        self.canvas_roi = tk.Canvas(grid_frame, width=400, height=300, bg='gray20')
        self.canvas_roi.grid(row=1, column=0, padx=5, pady=5)
        ttk.Label(grid_frame, text="ROI適用").grid(row=1, column=0, sticky='n')
        
        self.canvas_analysis = tk.Canvas(grid_frame, width=400, height=300, bg='gray20')
        self.canvas_analysis.grid(row=1, column=1, padx=5, pady=5)
        ttk.Label(grid_frame, text="分析結果").grid(row=1, column=1, sticky='n')
        
        # 右側: ラベル情報と評価
        right_frame = ttk.Frame(main_frame, width=350)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)
        right_frame.pack_propagate(False)
        
        # 進捗表示
        self.progress_label = ttk.Label(right_frame, text="", font=('Arial', 14, 'bold'))
        self.progress_label.pack(pady=10)
        
        # ファイル名
        self.filename_label = ttk.Label(right_frame, text="", font=('Arial', 10))
        self.filename_label.pack(pady=5)
        
        # ラベル表示フレーム
        label_frame = ttk.LabelFrame(right_frame, text="検出結果 (V3)", padding="10")
        label_frame.pack(fill=tk.X, pady=10)
        
        self.labels_text = tk.Text(label_frame, height=15, width=40, font=('Consolas', 11))
        self.labels_text.pack(fill=tk.X)
        
        # 評価セクション
        eval_frame = ttk.LabelFrame(right_frame, text="評価（1-10点）", padding="10")
        eval_frame.pack(fill=tk.X, pady=10)
        
        # スコアスライダー
        self.score_var = tk.IntVar(value=5)
        ttk.Label(eval_frame, text="スコア:").pack(side=tk.LEFT)
        self.score_slider = ttk.Scale(eval_frame, from_=1, to=10, variable=self.score_var, 
                                       orient=tk.HORIZONTAL, length=200)
        self.score_slider.pack(side=tk.LEFT, padx=10)
        self.score_display = ttk.Label(eval_frame, text="5", font=('Arial', 14, 'bold'))
        self.score_display.pack(side=tk.LEFT)
        
        # スコア表示更新
        self.score_var.trace('w', lambda *args: self.score_display.config(text=str(self.score_var.get())))
        
        # コメント
        comment_frame = ttk.LabelFrame(right_frame, text="コメント（任意）", padding="5")
        comment_frame.pack(fill=tk.X, pady=5)
        self.comment_entry = ttk.Entry(comment_frame, width=40)
        self.comment_entry.pack(fill=tk.X)
        
        # ナビゲーションボタン
        nav_frame = ttk.Frame(right_frame)
        nav_frame.pack(fill=tk.X, pady=20)
        
        self.prev_btn = ttk.Button(nav_frame, text="← 前へ (Esc)", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT, padx=5)
        
        self.next_btn = ttk.Button(nav_frame, text="次へ (Enter) →", command=self._next_image)
        self.next_btn.pack(side=tk.RIGHT, padx=5)
        
        # 完了ボタン
        self.finish_btn = ttk.Button(right_frame, text="評価完了・保存", 
                                      command=self._finish_evaluation)
        self.finish_btn.pack(pady=10)
        
        # キーバインド
        self.root.bind('<Return>', lambda e: self._next_image())
        self.root.bind('<Escape>', lambda e: self._prev_image())
        self.root.bind('<Right>', lambda e: self._next_image())
        self.root.bind('<Left>', lambda e: self._prev_image())
        
        # 数字キーでスコア設定
        for i in range(1, 10):
            self.root.bind(str(i), lambda e, score=i: self.score_var.set(score))
        self.root.bind('0', lambda e: self.score_var.set(10))
    
    def _load_current_image(self):
        """現在の画像を読み込んで表示"""
        if self.current_idx >= len(self.image_files):
            self._finish_evaluation()
            return
        
        image_path = self.image_files[self.current_idx]
        
        # 進捗更新
        self.progress_label.config(text=f"画像 {self.current_idx + 1} / {len(self.image_files)}")
        self.filename_label.config(text=image_path.name)
        
        # 画像読み込み
        image = cv2.imread(str(image_path))
        if image is None:
            messagebox.showerror("エラー", f"画像を読み込めません: {image_path}")
            return
        
        height, width = image.shape[:2]
        
        # 1. オリジナル画像
        self._display_image(self.canvas_original, image)
        
        # 2. 壁検出
        red_mask = self.labeler.detect_red_walls(image)
        walls_img = cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR)
        walls_img[:, :, 0] = 0  # 赤色で表示
        walls_img[:, :, 1] = 0
        self._display_image(self.canvas_walls, walls_img)
        
        # 3. ROI適用
        roi_mask, roi_top = self.labeler.apply_roi(red_mask, height)
        roi_img = image.copy()
        roi_img[:roi_top, :] = roi_img[:roi_top, :] // 3  # 上部を暗く
        roi_img[roi_mask > 0] = [0, 0, 255]  # 壁を赤で表示
        cv2.line(roi_img, (0, roi_top), (width, roi_top), (0, 255, 0), 2)
        self._display_image(self.canvas_roi, roi_img)
        
        # 4. 分析結果
        result = self.labeler.process_image(str(image_path))
        
        analysis_img = image.copy()
        # ROIラインを描画
        cv2.line(analysis_img, (0, roi_top), (width, roi_top), (0, 255, 0), 2)
        
        # 進路情報を描画
        if result:
            for i, path in enumerate(result.get('paths', [])[:result.get('num_paths', 1)]):
                if path.get('valid', False):
                    center_x = int(path.get('center_x', width/2))
                    direction = path.get('direction', 'straight')
                    
                    # 中心線
                    cv2.line(analysis_img, (center_x, height), (center_x, roi_top), (255, 255, 0), 2)
                    
                    # 方向矢印
                    if direction == 'left':
                        cv2.arrowedLine(analysis_img, (center_x, height//2), 
                                       (center_x - 30, height//2 - 30), (255, 0, 255), 3)
                    elif direction == 'right':
                        cv2.arrowedLine(analysis_img, (center_x, height//2), 
                                       (center_x + 30, height//2 - 30), (255, 0, 255), 3)
                    else:
                        cv2.arrowedLine(analysis_img, (center_x, height//2), 
                                       (center_x, height//2 - 40), (255, 0, 255), 3)
        
        self._display_image(self.canvas_analysis, analysis_img)
        
        # ラベル情報表示
        self._display_labels(result)
        
        # 前の評価があれば復元
        if self.current_idx < len(self.evaluations):
            eval_data = self.evaluations[self.current_idx]
            self.score_var.set(eval_data.get('score', 5))
            self.comment_entry.delete(0, tk.END)
            self.comment_entry.insert(0, eval_data.get('comment', ''))
        else:
            self.score_var.set(5)
            self.comment_entry.delete(0, tk.END)
    
    def _display_image(self, canvas, cv_image):
        """OpenCV画像をキャンバスに表示"""
        # リサイズ
        canvas_width = 400
        canvas_height = 300
        h, w = cv_image.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(cv_image, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(img)
        
        canvas.delete("all")
        canvas.create_image(canvas_width//2, canvas_height//2, image=photo)
        canvas.image = photo
    
    def _display_labels(self, result):
        """ラベル情報を表示"""
        self.labels_text.delete(1.0, tk.END)
        
        if result is None:
            self.labels_text.insert(tk.END, "結果なし")
            return
        
        text = f"進路数: {result.get('num_paths', 0)}\n"
        text += f"信頼度: {result.get('confidence', 0):.2f}\n"
        text += "-" * 30 + "\n"
        
        for i, path in enumerate(result.get('paths', [])[:result.get('num_paths', 1)]):
            if path.get('valid', False):
                text += f"\n【進路 {i+1}】\n"
                text += f"  方向: {path.get('direction', 'N/A')}\n"
                text += f"  角度: {path.get('angle', 0):.1f}°\n"
                text += f"  段階: {path.get('stage', 'N/A')}\n"
                text += f"  距離: {path.get('distance', 0):.2f}\n"
        
        self.labels_text.insert(tk.END, text)
    
    def _save_current_evaluation(self):
        """現在の評価を保存"""
        if self.current_idx >= len(self.image_files):
            return
        
        image_path = self.image_files[self.current_idx]
        result = self.labeler.process_image(str(image_path))
        
        eval_data = {
            'image': image_path.name,
            'score': self.score_var.get(),
            'comment': self.comment_entry.get(),
            'labels': result,
        }
        
        if self.current_idx < len(self.evaluations):
            self.evaluations[self.current_idx] = eval_data
        else:
            self.evaluations.append(eval_data)
    
    def _next_image(self):
        """次の画像へ"""
        self._save_current_evaluation()
        self.current_idx += 1
        if self.current_idx >= len(self.image_files):
            self._finish_evaluation()
        else:
            self._load_current_image()
    
    def _prev_image(self):
        """前の画像へ"""
        self._save_current_evaluation()
        if self.current_idx > 0:
            self.current_idx -= 1
            self._load_current_image()
    
    def _finish_evaluation(self):
        """評価を完了"""
        self._save_current_evaluation()
        
        # 結果を計算
        scores = [e['score'] for e in self.evaluations]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        # 結果を保存
        output_dir = Path("pipeline_work")
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"label_eval_v3_{timestamp}.json"
        
        result = {
            'timestamp': timestamp,
            'version': 'v3',
            'average_score': avg_score,
            'passed': avg_score >= 7.0,
            'evaluations': self.evaluations,
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        # 結果表示
        status = "PASS ✓" if avg_score >= 7.0 else "FAIL ✗"
        msg = f"評価完了！\n\n平均スコア: {avg_score:.2f}/10\n結果: {status}\n\n保存先: {output_file}"
        messagebox.showinfo("評価結果", msg)
        
        print(f"\n{'='*50}")
        print(f"ラベル評価結果 (V3)")
        print(f"{'='*50}")
        print(f"平均スコア: {avg_score:.2f}/10")
        print(f"結果: {status}")
        print(f"保存先: {output_file}")
        print(f"{'='*50}")
        
        self.root.quit()
    
    def run(self):
        """評価ツールを実行"""
        self.root.mainloop()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Label Evaluation Tool V3")
    parser.add_argument('--images', type=str, default='images', help='画像ディレクトリ')
    parser.add_argument('--samples', type=int, default=15, help='評価サンプル数')
    
    args = parser.parse_args()
    
    tool = LabelEvaluationToolV3(images_dir=args.images, num_samples=args.samples)
    tool.run()
