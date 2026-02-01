"""現在のv4と7.93評価時を比較"""
import json
from auto_labeler_v4 import AutoLabelerV4

# 7.93/10の評価ログ
with open('pipeline_work/label_eval_v4_20260127_054014.json', 'r', encoding='utf-8') as f:
    good_data = json.load(f)

labeler = AutoLabelerV4()

print("=== 7.93評価時 vs 現在のv4 ===")
print(f"{'Image':25s} | {'7.93時':15s} | {'現在':15s} | 一致")
print("-" * 70)

match_count = 0
total = 0

for img in good_data['evaluations'].keys():
    old = good_data['evaluations'][img]['label']
    old_dir = old['paths'][0]['direction']
    old_num = old['num_paths']
    old_score = good_data['evaluations'][img]['score']
    
    # 現在のv4で処理
    result = labeler.analyze_image(f'images/{img}')
    if result:
        new_dir = result['paths'][0]['direction']
        new_num = result['num_paths']
        
        match = (old_dir == new_dir) and (old_num == new_num)
        match_count += 1 if match else 0
        total += 1
        
        match_str = "✓" if match else "✗"
        print(f"{img[:25]:25s} | np={old_num} dir={old_dir:8s} | np={new_num} dir={new_dir:8s} | {match_str}")

print("-" * 70)
print(f"一致率: {match_count}/{total} ({100*match_count/total:.1f}%)")
