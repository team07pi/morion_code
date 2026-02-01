"""
7.93/10評価時と同じ画像セットでv4を評価する
"""

import json
from pathlib import Path
from auto_labeler_v4 import AutoLabelerV4

# 7.93評価時の画像リスト
with open('pipeline_work/label_eval_v4_20260127_054014.json', 'r') as f:
    best_eval = json.load(f)

images = list(best_eval['evaluations'].keys())
print(f"7.93評価時の画像数: {len(images)}")

# 現在のv4で分析
labeler = AutoLabelerV4()

print("\n=== 7.93評価時 vs 現在のv4 ===\n")

matches = 0
diffs = []

for img in images:
    # 7.93時の結果
    old_result = best_eval['evaluations'][img]['label']
    old_num_paths = old_result['num_paths']
    old_direction = old_result['paths'][0]['direction']
    
    # 現在のv4
    new_result = labeler.analyze_image(f"images/{img}")
    new_num_paths = new_result['num_paths']
    new_direction = new_result['paths'][0]['direction']
    
    if old_num_paths == new_num_paths and old_direction == new_direction:
        matches += 1
        print(f"✓ {img}: num_paths={new_num_paths}, dir={new_direction}")
    else:
        print(f"✗ {img}:")
        print(f"  7.93時: num_paths={old_num_paths}, dir={old_direction}")
        print(f"  現在:   num_paths={new_num_paths}, dir={new_direction}")
        diffs.append(img)

print(f"\n一致率: {matches}/{len(images)} ({matches/len(images)*100:.1f}%)")
print(f"差異がある画像: {diffs}")
