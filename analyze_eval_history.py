"""評価ログの分析"""
import json
import os

files = [
    'pipeline_work/label_eval_v4_20260127_050603.json',
    'pipeline_work/label_eval_v4_20260127_054014.json',
    'pipeline_work/label_eval_v4_20260127_055520.json',
    'pipeline_work/label_eval_v4_20260127_060421.json',
    'pipeline_work/label_eval_v4_20260127_061320.json',
]

print("=== 評価履歴 ===")
for f in files:
    if os.path.exists(f):
        with open(f, 'r', encoding='utf-8') as fp:
            data = json.load(fp)
        avg = data.get('average_score', 0)
        passed = data.get('passed', False)
        count = len(data.get('evaluations', []))
        name = os.path.basename(f)
        status = "PASS" if passed else "FAIL"
        print(f"{name}: avg={avg:.2f}, count={count}, {status}")
        
        # 各画像のスコア
        for ev in data.get('evaluations', []):
            img = ev.get('image', '')
            score = ev.get('score', 0)
            notes = ev.get('notes', '')
            if notes:
                print(f"  {img}: {score}/10 - {notes}")

print()
print("=== 最も良かった評価の詳細 ===")
# 054014が7.93で最高だった
best_file = 'pipeline_work/label_eval_v4_20260127_054014.json'
if os.path.exists(best_file):
    with open(best_file, 'r', encoding='utf-8') as fp:
        data = json.load(fp)
    print(f"File: {best_file}")
    print(f"Average: {data.get('average_score', 0):.2f}")
    for ev in data.get('evaluations', []):
        img = ev.get('image', '')
        score = ev.get('score', 0)
        notes = ev.get('notes', '')
        print(f"  {img}: {score}/10" + (f" - {notes}" if notes else ""))
