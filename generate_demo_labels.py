"""
デモ用のサンプルラベルを自動生成するスクリプト
実際の使用時は labeling_tool.py を使って手動でラベル付けしてください
"""

import os
import json
import random
import glob

def generate_demo_labels(images_dir, output_file, num_samples=100):
    """
    デモ用にランダムなラベルを生成
    
    注意: これはあくまでテスト用です。
    実際のモデル学習には、正確に手動でラベル付けしたデータが必要です。
    """
    # 画像ファイルを取得
    image_files = sorted(
        glob.glob(os.path.join(images_dir, "*.jpg")),
        key=lambda x: int(os.path.basename(x).split('_')[0])
    )
    
    # サンプル数を制限
    if len(image_files) > num_samples:
        # 均等にサンプリング
        step = len(image_files) // num_samples
        image_files = image_files[::step][:num_samples]
    
    print(f"Generating labels for {len(image_files)} images...")
    
    labels = {}
    directions = ['left', 'center', 'right']
    curve_types = ['straight', 'gentle', 'sharp']
    
    for img_path in image_files:
        img_name = os.path.basename(img_path)
        
        # ランダムなラベルを生成（デモ用）
        labels[img_name] = {
            'direction': random.choice(directions),
            'curve_entry': round(random.uniform(0, 1), 2),
            'angle': round(random.uniform(-45, 45), 1),
            'curve_type': random.choice(curve_types)
        }
    
    # 保存
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    
    print(f"Labels saved to {output_file}")
    print(f"Total labels: {len(labels)}")
    
    # 統計を表示
    dir_counts = {d: sum(1 for l in labels.values() if l['direction'] == d) for d in directions}
    type_counts = {t: sum(1 for l in labels.values() if l['curve_type'] == t) for t in curve_types}
    
    print(f"\nDirection distribution: {dir_counts}")
    print(f"Curve type distribution: {type_counts}")
    
    return labels


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--output', type=str, default='labels_demo.json')
    parser.add_argument('--num_samples', type=int, default=100)
    args = parser.parse_args()
    
    generate_demo_labels(args.images_dir, args.output, args.num_samples)
