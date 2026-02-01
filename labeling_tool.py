"""
画像ラベリングツール
自律走行ミニカーの画像に対して以下の情報をラベル付けします：
- 侵入方向 (左/中央/右)
- カーブ侵入度 (0.0 - 1.0)
- 角度 (-45度 〜 +45度)
"""

import os
import json
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import glob

class LabelingTool:
    def __init__(self, root, images_dir="images", labels_file="labels.json"):
        self.root = root
        self.root.title("自律走行ミニカー ラベリングツール")
        self.root.geometry("1200x800")
        
        self.images_dir = images_dir
        self.labels_file = labels_file
        
        # 画像リストを取得（ソート済み）
        self.image_files = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg")),
            key=lambda x: int(os.path.basename(x).split('_')[0])
        )
        self.current_index = 0
        
        # ラベルデータを読み込み
        self.labels = self.load_labels()
        
        # 最後にラベル付けした位置から再開
        self.find_next_unlabeled()
        
        self.setup_ui()
        self.load_current_image()
    
    def load_labels(self):
        """既存のラベルファイルを読み込み"""
        if os.path.exists(self.labels_file):
            with open(self.labels_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def save_labels(self):
        """ラベルをファイルに保存"""
        with open(self.labels_file, 'w', encoding='utf-8') as f:
            json.dump(self.labels, f, indent=2, ensure_ascii=False)
    
    def find_next_unlabeled(self):
        """次のラベル付けされていない画像を探す"""
        for i, img_path in enumerate(self.image_files):
            img_name = os.path.basename(img_path)
            if img_name not in self.labels:
                self.current_index = i
                return
    
    def setup_ui(self):
        """UIを設定"""
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 画像表示エリア
        self.image_label = ttk.Label(main_frame)
        self.image_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # ファイル情報
        self.info_label = ttk.Label(main_frame, text="", font=('Arial', 12))
        self.info_label.grid(row=1, column=0, columnspan=3, pady=5)
        
        # プログレスバー
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        # ラベル付けコントロール
        control_frame = ttk.LabelFrame(main_frame, text="ラベル設定", padding="10")
        control_frame.grid(row=3, column=0, columnspan=3, pady=10, sticky=(tk.W, tk.E))
        
        # 侵入方向
        ttk.Label(control_frame, text="侵入方向:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.direction_var = tk.StringVar(value="center")
        direction_frame = ttk.Frame(control_frame)
        direction_frame.grid(row=0, column=1, sticky=tk.W)
        
        ttk.Radiobutton(direction_frame, text="左 (←)", variable=self.direction_var, value="left").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(direction_frame, text="中央 (↑)", variable=self.direction_var, value="center").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(direction_frame, text="右 (→)", variable=self.direction_var, value="right").pack(side=tk.LEFT, padx=5)
        
        # カーブ侵入度
        ttk.Label(control_frame, text="カーブ侵入度 (0-100%):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.curve_var = tk.DoubleVar(value=0)
        curve_frame = ttk.Frame(control_frame)
        curve_frame.grid(row=1, column=1, sticky=(tk.W, tk.E))
        
        self.curve_scale = ttk.Scale(curve_frame, from_=0, to=100, variable=self.curve_var, orient=tk.HORIZONTAL, length=400)
        self.curve_scale.pack(side=tk.LEFT, padx=5)
        self.curve_label = ttk.Label(curve_frame, text="0%")
        self.curve_label.pack(side=tk.LEFT)
        self.curve_var.trace_add('write', self.update_curve_label)
        
        # 角度
        ttk.Label(control_frame, text="角度 (-45° 〜 +45°):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.angle_var = tk.DoubleVar(value=0)
        angle_frame = ttk.Frame(control_frame)
        angle_frame.grid(row=2, column=1, sticky=(tk.W, tk.E))
        
        self.angle_scale = ttk.Scale(angle_frame, from_=-45, to=45, variable=self.angle_var, orient=tk.HORIZONTAL, length=400)
        self.angle_scale.pack(side=tk.LEFT, padx=5)
        self.angle_label = ttk.Label(angle_frame, text="0°")
        self.angle_label.pack(side=tk.LEFT)
        self.angle_var.trace_add('write', self.update_angle_label)
        
        # カーブの種類
        ttk.Label(control_frame, text="カーブタイプ:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.curve_type_var = tk.StringVar(value="straight")
        curve_type_frame = ttk.Frame(control_frame)
        curve_type_frame.grid(row=3, column=1, sticky=tk.W)
        
        ttk.Radiobutton(curve_type_frame, text="直線", variable=self.curve_type_var, value="straight").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(curve_type_frame, text="緩やかなカーブ", variable=self.curve_type_var, value="gentle").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(curve_type_frame, text="急カーブ", variable=self.curve_type_var, value="sharp").pack(side=tk.LEFT, padx=5)
        
        # ボタンフレーム
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, columnspan=3, pady=10)
        
        ttk.Button(button_frame, text="◀ 前へ (A)", command=self.prev_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="保存 (S)", command=self.save_current_label).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="保存して次へ (D)", command=self.save_and_next).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="スキップ (F)", command=self.next_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="終了", command=self.on_close).pack(side=tk.LEFT, padx=5)
        
        # ジャンプ機能
        jump_frame = ttk.Frame(main_frame)
        jump_frame.grid(row=5, column=0, columnspan=3, pady=5)
        ttk.Label(jump_frame, text="画像番号へジャンプ:").pack(side=tk.LEFT)
        self.jump_entry = ttk.Entry(jump_frame, width=10)
        self.jump_entry.pack(side=tk.LEFT, padx=5)
        ttk.Button(jump_frame, text="ジャンプ", command=self.jump_to_image).pack(side=tk.LEFT)
        
        # キーバインド
        self.root.bind('<a>', lambda e: self.prev_image())
        self.root.bind('<s>', lambda e: self.save_current_label())
        self.root.bind('<d>', lambda e: self.save_and_next())
        self.root.bind('<f>', lambda e: self.next_image())
        self.root.bind('<Left>', lambda e: self.direction_var.set("left"))
        self.root.bind('<Up>', lambda e: self.direction_var.set("center"))
        self.root.bind('<Right>', lambda e: self.direction_var.set("right"))
        
        # ウィンドウを閉じる時の処理
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
    
    def update_curve_label(self, *args):
        """カーブ侵入度ラベルを更新"""
        self.curve_label.config(text=f"{int(self.curve_var.get())}%")
    
    def update_angle_label(self, *args):
        """角度ラベルを更新"""
        self.angle_label.config(text=f"{int(self.angle_var.get())}°")
    
    def load_current_image(self):
        """現在の画像を読み込んで表示"""
        if not self.image_files:
            messagebox.showinfo("情報", "画像が見つかりません")
            return
        
        img_path = self.image_files[self.current_index]
        img_name = os.path.basename(img_path)
        
        # 画像を読み込み
        img = Image.open(img_path)
        # リサイズ（表示用）
        display_size = (640, 480)
        img.thumbnail(display_size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.photo)
        
        # 情報更新
        labeled_count = len(self.labels)
        total_count = len(self.image_files)
        self.info_label.config(text=f"ファイル: {img_name} ({self.current_index + 1}/{total_count}) | ラベル済み: {labeled_count}")
        
        # プログレスバー更新
        if total_count > 0:
            self.progress_var.set((labeled_count / total_count) * 100)
        
        # 既存のラベルがあれば読み込み
        if img_name in self.labels:
            label = self.labels[img_name]
            self.direction_var.set(label.get('direction', 'center'))
            self.curve_var.set(label.get('curve_entry', 0) * 100)
            self.angle_var.set(label.get('angle', 0))
            self.curve_type_var.set(label.get('curve_type', 'straight'))
    
    def save_current_label(self):
        """現在の画像のラベルを保存"""
        if not self.image_files:
            return
        
        img_path = self.image_files[self.current_index]
        img_name = os.path.basename(img_path)
        
        self.labels[img_name] = {
            'direction': self.direction_var.get(),
            'curve_entry': self.curve_var.get() / 100.0,  # 0-1に正規化
            'angle': self.angle_var.get(),
            'curve_type': self.curve_type_var.get()
        }
        
        self.save_labels()
        self.load_current_image()  # 情報更新
    
    def save_and_next(self):
        """保存して次の画像へ"""
        self.save_current_label()
        self.next_image()
    
    def next_image(self):
        """次の画像へ"""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.load_current_image()
    
    def prev_image(self):
        """前の画像へ"""
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()
    
    def jump_to_image(self):
        """指定した番号の画像へジャンプ"""
        try:
            target = int(self.jump_entry.get())
            # ファイル名から番号を探す
            for i, img_path in enumerate(self.image_files):
                img_num = int(os.path.basename(img_path).split('_')[0])
                if img_num == target:
                    self.current_index = i
                    self.load_current_image()
                    return
            messagebox.showwarning("警告", f"画像番号 {target} が見つかりません")
        except ValueError:
            messagebox.showwarning("警告", "有効な数字を入力してください")
    
    def on_close(self):
        """アプリケーション終了時の処理"""
        self.save_labels()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = LabelingTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
