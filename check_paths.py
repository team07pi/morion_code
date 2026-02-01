"""2358のパス情報確認"""
from auto_labeler_v4 import AutoLabelerV4

labeler = AutoLabelerV4()
result = labeler.analyze_image('images/2358_cam_image_array_.jpg')

print('num_paths:', result['num_paths'])
print('paths count:', len(result['paths']))
print()

for i, p in enumerate(result['paths']):
    print(f"Path {i}:")
    print(f"  valid: {p.get('valid', 'N/A')}")
    print(f"  direction: {p.get('direction', 'N/A')}")
    print(f"  angle: {p.get('angle', 'N/A')}")
    print(f"  stage: {p.get('stage', 'N/A')}")
    print()
