"""
ラベル評価ツール v5
auto_labeler_v5.pyの出力を評価するためのGUIツール

レイアウト:
- 左側: 2x2グリッド（オリジナル、壁検出、繋がり地面、詳細テキスト）
- 右側: ラベル詳細（スクロール不可）
- 下側: 評価クイックボタン（1-10点）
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

from auto_labeler_v5 import AutoLabelerV5


class LabelEvaluationToolV5:
    def __init__(self, images_dir="images", num_samples=15):
        self.images_dir = images_dir
        self.num_samples = num_samples
        self.labeler = AutoLabelerV5()
        
        # 評価結果
        self.evaluations = {}
        self.current_idx = 0
        self.current_result = None
        
        # 画像リストを取得
        self.image_files = self._get_random_samples()
        
        # GUI初期化
        self.root = tk.Tk()
        self.root.title("Label Evaluation Tool v5 (Ground-based Detection)")
        self.root.geometry("1300x850")
        self.root.configure(bg='#2b2b2b')
        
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
        # スタイル設定
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#2b2b2b')
        style.configure('TLabel', background='#2b2b2b', foreground='white')
        style.configure('TLabelframe', background='#2b2b2b', foreground='white')
        style.configure('TLabelframe.Label', background='#2b2b2b', foreground='white')
        style.configure('TButton', padding=5)
        
        # メインコンテナ
        main_container = ttk.Frame(self.root, padding="10")
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # 上部エリア（画像とラベル）
        top_frame = ttk.Frame(main_container)
        top_frame.pack(fill=tk.BOTH, expand=True)
        
        # ===== 左側: 2x2グリッド =====
        left_frame = ttk.Frame(top_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        grid_frame = ttk.Frame(left_frame)
        grid_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # キャンバスサイズ
        canvas_w, canvas_h = 320, 240
        
        # 1. オリジナル画像
        frame1 = ttk.LabelFrame(grid_frame, text="オリジナル画像", padding=3)
        frame1.grid(row=0, column=0, padx=3, pady=3, sticky='nsew')
        self.canvas_original = tk.Canvas(frame1, width=canvas_w, height=canvas_h, bg='#1a1a1a', highlightthickness=0)
        self.canvas_original.pack()
        
        # 2. 壁・地面検出
        frame2 = ttk.LabelFrame(grid_frame, text="壁(赤)/地面(黒)検出", padding=3)
        frame2.grid(row=0, column=1, padx=3, pady=3, sticky='nsew')
        self.canvas_walls = tk.Canvas(frame2, width=canvas_w, height=canvas_h, bg='#1a1a1a', highlightthickness=0)
        self.canvas_walls.pack()
        
        # 3. 繋がっている地面
        frame3 = ttk.LabelFrame(grid_frame, text="繋がっている地面(緑)", padding=3)
        frame3.grid(row=1, column=0, padx=3, pady=3, sticky='nsew')
        self.canvas_connected = tk.Canvas(frame3, width=canvas_w, height=canvas_h, bg='#1a1a1a', highlightthickness=0)
        self.canvas_connected.pack()
        
        # 4. 詳細情報テキスト
        frame4 = ttk.LabelFrame(grid_frame, text="デバッグ情報", padding=3)
        frame4.grid(row=1, column=1, padx=3, pady=3, sticky='nsew')
        self.debug_text = tk.Text(frame4, width=40, height=14, font=('Consolas', 14),
                                   bg='#1a1a1a', fg='#00ff00', insertbackground='white')
        self.debug_text.pack(fill=tk.BOTH, expand=True)
        
        # グリッドの重み設定
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)
        grid_frame.rowconfigure(0, weight=1)
        grid_frame.rowconfigure(1, weight=1)
        
        # ===== 右側: ラベル詳細 =====
        right_frame = ttk.Frame(top_frame, width=350)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)
        right_frame.pack_propagate(False)
        
        # 進捗表示
        progress_frame = ttk.Frame(right_frame)
        progress_frame.pack(fill=tk.X, pady=5)
        
        self.progress_label = ttk.Label(progress_frame, text="", font=('Arial', 16, 'bold'))
        self.progress_label.pack()
        
        self.filename_label = ttk.Label(progress_frame, text="", font=('Consolas', 10))
        self.filename_label.pack()
        
        # ラベル詳細（スクロール不可）
        label_frame = ttk.LabelFrame(right_frame, text="検出結果 (V5)", padding=10)
        label_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        self.labels_display = tk.Label(label_frame, text="", font=('Consolas', 16),
                                        bg='#1a1a1a', fg='white', anchor='nw', justify='left',
                                        padx=10, pady=10)
        self.labels_display.pack(fill=tk.BOTH, expand=True)
        
        # ナビゲーション
        nav_frame = ttk.Frame(right_frame)
        nav_frame.pack(fill=tk.X, pady=10)
        
        self.prev_btn = ttk.Button(nav_frame, text="← 前へ (←)", command=self._prev_image, width=12)
        self.prev_btn.pack(side=tk.LEFT)
        
        self.next_btn = ttk.Button(nav_frame, text="次へ (→) →", command=self._next_image, width=12)
        self.next_btn.pack(side=tk.RIGHT)
        
        # ===== 下部: 評価クイックボタン =====
        bottom_frame = ttk.Frame(main_container)
        bottom_frame.pack(fill=tk.X, pady=10)
        
        # 評価セクション
        eval_frame = ttk.LabelFrame(bottom_frame, text="評価（クリックまたは数字キー 1-9, 0=10）", padding=10)
        eval_frame.pack(fill=tk.X)
        
        # スコアボタン
        btn_frame = ttk.Frame(eval_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        self.score_var = tk.IntVar(value=5)
        self.score_buttons = []
        
        # 1-10のボタンを作成
        colors = ['#ff4444', '#ff6644', '#ff8844', '#ffaa44', '#ffcc44',
                  '#dddd44', '#aadd44', '#88dd44', '#44dd44', '#00ff00']
        
        for i in range(1, 11):
            btn = tk.Button(btn_frame, text=str(i), width=5, height=2,
                           font=('Arial', 12, 'bold'),
                           bg=colors[i-1], fg='black',
                           command=lambda x=i: self._set_score_and_next(x))
            btn.pack(side=tk.LEFT, padx=3)
            self.score_buttons.append(btn)
        
        # コメント入力
        comment_frame = ttk.Frame(eval_frame)
        comment_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(comment_frame, text="コメント:").pack(side=tk.LEFT)
        self.comment_entry = ttk.Entry(comment_frame, width=60)
        self.comment_entry.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
        
        # 完了ボタン
        self.finish_btn = ttk.Button(comment_frame, text="評価完了・保存", 
                                      command=self._finish_evaluation, width=15)
        self.finish_btn.pack(side=tk.RIGHT)
        
        # キーバインド
        self.root.bind('<Return>', lambda e: self._next_image())
        self.root.bind('<Right>', lambda e: self._next_image())
        self.root.bind('<Left>', lambda e: self._prev_image())
        self.root.bind('<Escape>', lambda e: self._prev_image())
        
        # 数字キーでスコア設定して次へ
        for i in range(1, 10):
            self.root.bind(str(i), lambda e, score=i: self._set_score_and_next(score))
        self.root.bind('0', lambda e: self._set_score_and_next(10))
    
    def _set_score_and_next(self, score):
        """スコアを設定して次の画像へ"""
        self.score_var.set(score)
        self._highlight_score_button(score)
        self._save_current_evaluation()
        
        # 少し待ってから次へ
        self.root.after(100, self._next_image)
    
    def _highlight_score_button(self, score):
        """選択されたスコアボタンをハイライト"""
        for i, btn in enumerate(self.score_buttons):
            if i + 1 == score:
                btn.configure(relief=tk.SUNKEN, borderwidth=3)
            else:
                btn.configure(relief=tk.RAISED, borderwidth=1)
    
    def _load_current_image(self):
        """現在の画像を読み込んで表示"""
        if self.current_idx >= len(self.image_files):
            self._finish_evaluation()
            return
        
        image_path = self.image_files[self.current_idx]
        
        # 進捗更新
        self.progress_label.config(text=f"画像 {self.current_idx + 1} / {len(self.image_files)}")
        self.filename_label.config(text=image_path.name)
        
        # デバッグ可視化を取得
        vis_original, vis_walls, vis_connected, vis_analysis = \
            self.labeler.get_debug_visualization(str(image_path))
        
        if vis_original is None:
            messagebox.showerror("エラー", f"画像を読み込めません: {image_path}")
            return
        
        # 各キャンバスに表示
        self._display_image(self.canvas_original, vis_original)
        self._display_image(self.canvas_walls, vis_walls)
        self._display_image(self.canvas_connected, vis_connected)
        
        # ラベル情報取得
        self.current_result = self.labeler.analyze_image(str(image_path))
        
        # ラベル詳細を表示
        self._display_labels(self.current_result)
        
        # デバッグ情報を表示
        self._display_debug_info(self.current_result)
        
        # 前の評価があれば復元
        img_name = image_path.name
        if img_name in self.evaluations:
            eval_data = self.evaluations[img_name]
            self.score_var.set(int(eval_data.get('score', 5)))
            self._highlight_score_button(int(eval_data.get('score', 5)))
            self.comment_entry.delete(0, tk.END)
            self.comment_entry.insert(0, eval_data.get('feedback', ''))
        else:
            self.score_var.set(5)
            self._highlight_score_button(0)  # 何も選択されていない
            self.comment_entry.delete(0, tk.END)
    
    def _display_image(self, canvas, cv_image):
        """OpenCV画像をキャンバスに表示"""
        canvas_width = canvas.winfo_reqwidth()
        canvas_height = canvas.winfo_reqheight()
        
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
        """ラベル情報を表示（スクロール不可）"""
        if result is None:
            self.labels_display.config(text="結果なし")
            return
        
        lines = []
        lines.append(f"進路数: {result.get('num_paths', 0)}")
        lines.append(f"信頼度: {result.get('confidence', 0):.2f}")
        lines.append("-" * 25)
        
        for i, path in enumerate(result.get('paths', [])[:result.get('num_paths', 1)]):
            if path.get('valid', False):
                path_type = "メイン" if path.get('is_main', False) else "脇道"
                lines.append(f"")
                lines.append(f"【進路 {i+1}】({path_type})")
                
                # 進行方向の表示（straightでも微妙な傾きを表示）
                direction = path.get('direction', 'N/A')
                debug = path.get('debug', {})
                forward_offset = debug.get('forward_offset', 0)
                
                if direction == 'straight':
                    # 微妙な傾きを矢印で表示
                    if forward_offset > 0:
                        tilt = f"straight (→右寄り {forward_offset:.1f}px)"
                    elif forward_offset < 0:
                        tilt = f"straight (←左寄り {abs(forward_offset):.1f}px)"
                    else:
                        tilt = "straight (中央)"
                    lines.append(f"  進行方向: {tilt}")
                else:
                    lines.append(f"  進行方向: {direction}")
                
                lines.append(f"  角度: {path.get('angle', 0):.1f}°")
                lines.append(f"  段階: {path.get('stage', 'N/A')}")
                lines.append(f"  距離: {path.get('distance', 0):.2f}")
        
        self.labels_display.config(text='\n'.join(lines))
    
    def _display_debug_info(self, result):
        """デバッグ情報を表示"""
        self.debug_text.delete(1.0, tk.END)
        
        if result is None:
            return
        
        text = "=== V5 Ground-Based Detection ===\n\n"
        
        for i, path in enumerate(result.get('paths', [])[:result.get('num_paths', 1)]):
            if path.get('valid', False) and 'debug' in path:
                debug = path['debug']
                text += f"Path {i+1}:\n"
                text += f"  forward_offset: {debug.get('forward_offset', 0):.2f}\n"
                text += f"  offset_threshold: {debug.get('offset_threshold', 0):.2f}\n"
                text += f"  center_slope: {debug.get('center_slope', 0):.3f}\n"
                text += f"  area: {path.get('area', 0)}\n"
                text += "\n"
        
        text += f"Confidence: {result.get('confidence', 0):.3f}\n"
        
        self.debug_text.insert(tk.END, text)
    
    def _save_current_evaluation(self):
        """現在の評価を保存"""
        if self.current_idx >= len(self.image_files):
            return
        
        image_path = self.image_files[self.current_idx]
        
        self.evaluations[image_path.name] = {
            'score': float(self.score_var.get()),
            'feedback': self.comment_entry.get(),
            'label': self.current_result,
        }
    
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
        scores = [e['score'] for e in self.evaluations.values()]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        # 結果を保存
        output_dir = Path("pipeline_work")
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_dir / f"label_eval_v5_{timestamp}.json"
        
        result = {
            'timestamp': timestamp,
            'version': 'v5',
            'n_samples': len(self.evaluations),
            'avg_score': avg_score,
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
        print(f"=== Evaluation Complete (V5) ===")
        print(f"Average Score: {avg_score:.1f}/10")
        print(f"Result: {status}")
        print(f"Saved to: {output_file}")
        print(f"{'='*50}")
        
        self.root.quit()
    
    def run(self):
        """評価ツールを実行"""
        self.root.mainloop()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Label Evaluation Tool V5")
    parser.add_argument('--images', type=str, default='images', help='画像ディレクトリ')
    parser.add_argument('--samples', type=int, default=15, help='評価サンプル数')
    
    args = parser.parse_args()
    
    tool = LabelEvaluationToolV5(images_dir=args.images, num_samples=args.samples)
    tool.run()
