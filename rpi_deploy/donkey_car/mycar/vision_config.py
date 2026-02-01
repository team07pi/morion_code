"""
Vision Pilot Configuration
VisionPilotを使用するための設定

myconfig.pyに以下の設定を追加してください
"""

# ====================================================================
# Vision Pilot 設定
# ====================================================================

# VisionPilotのデバッグモード（Trueでログ出力が増える）
VISION_PILOT_DEBUG = False

# デフォルトのモデルタイプをvisionに設定
# manage.py drive で --type=vision を指定しなくても使える
DEFAULT_MODEL_TYPE = "vision"

# ====================================================================
# Vision Pilot 動作パラメータ
# （donkey_controller.pyで使用するパラメータのオーバーライド）
# ====================================================================

VISION_PILOT_CONFIG = {
    # ステアリング設定
    'steering_gain': 1.0,           # ステアリングの全体的なゲイン
    'max_steering': 1.0,            # 最大ステアリング値
    'straight_deadzone': 5.0,       # straight判定時のデッドゾーン（px）
    'steering_offset_scale': 0.02,  # forward_offsetからステアリングへの変換係数
    'steering_angle_scale': 0.015,  # angleからステアリングへの変換係数
    
    # スロットル設定
    'base_throttle': 0.3,           # 基本スロットル
    'max_throttle': 0.5,            # 最大スロットル
    'min_throttle': 0.15,           # 最小スロットル（停止しない）
    'curve_throttle_reduction': 0.3, # カーブ時のスロットル減少率
    
    # 画像サイズ（正規化用）
    'image_width': 640,
}

# ====================================================================
# 使用方法
# ====================================================================
"""
1. 基本的な使用方法:
   python manage.py drive --type=vision

2. ジョイスティック付きで使用:
   python manage.py drive --type=vision --js

3. myconfig.pyでデフォルトに設定した場合:
   python manage.py drive
   
4. パラメータ調整:
   VISION_PILOT_CONFIGの値を変更してチューニング

注意事項:
- VisionPilotはモデルファイルが不要（--modelオプション不要）
- 画像ベースの道路検出で自動運転
- 赤い壁と黒い地面を検出して進行方向を決定
"""
