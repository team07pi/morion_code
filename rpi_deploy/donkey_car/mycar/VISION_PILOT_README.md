# Vision Pilot for DonkeyCar

AutoLabelerV5とDonkeyControllerを使用した視覚ベースの自動運転システム

## 概要

Vision Pilotは機械学習モデルを使わずに、画像処理ベースで自動運転を行うシステムです。

### 特徴
- **モデルファイル不要**: 事前学習されたモデルが不要
- **リアルタイム処理**: 画像処理ベースで高速に動作
- **赤い壁と黒い地面の検出**: コースの境界を認識
- **進路追従**: 検出した道の中心を走行

## ファイル構成

```
donkey_car/
└── mycar/
    ├── manage.py            # DonkeyCar メイン（修正済み）
    ├── vision_pilot.py      # DonkeyCar パーツ
    ├── auto_labeler_v5.py   # 画像分析・道路検出
    ├── donkey_controller.py # 制御値計算
    ├── vision_config.py     # 設定テンプレート
    └── config.py            # DonkeyCar設定（VisionPilot設定追加済み）
```

## 使用方法

### 1. 基本的な起動

```bash
cd donkey_car/mycar
python manage.py drive --type=vision
```

### 2. ジョイスティック付きで起動

```bash
python manage.py drive --type=vision --js
```

### 3. デフォルトでVision Pilotを使用

`myconfig.py`に以下を追加:

```python
DEFAULT_MODEL_TYPE = "vision"
VISION_PILOT_DEBUG = False
```

その後は通常通り:

```bash
python manage.py drive
```

## 動作モード

DonkeyCarの通常の操作モードが使用できます:

- **user**: 手動操作（ジョイスティック/Web UI）
- **local_angle**: Vision Pilotのステアリング + 手動スロットル
- **local_pilot**: Vision Pilotによる完全自動

## パラメータ調整

### vision_config.pyの設定

```python
VISION_PILOT_CONFIG = {
    # ステアリング設定
    'steering_gain': 1.0,           # ステアリングの強さ
    'steering_offset_scale': 0.02,  # 進行方向オフセットの感度
    'steering_angle_scale': 0.015,  # 曲がり角度の感度
    
    # スロットル設定
    'base_throttle': 0.3,           # 基本速度
    'max_throttle': 0.5,            # 最高速度
    'min_throttle': 0.15,           # 最低速度
    'curve_throttle_reduction': 0.3, # カーブでの減速率
}
```

## トラブルシューティング

### インポートエラー

必要なファイルが同じディレクトリにあることを確認:

```bash
ls -la auto_labeler_v5.py donkey_controller.py vision_pilot.py
```

### 動作テスト

VisionPilotの単体テスト:

```bash
python vision_pilot.py /path/to/test_image.jpg --debug
```

## 技術詳細

### 画像処理パイプライン

1. **赤い壁の検出**: HSV色空間で赤色をマスク
2. **地面の検出**: 暗い部分（黒）を地面としてマスク、壁を除外
3. **ROI適用**: 画像上部30%をカット（空などの不要な部分を除外）
4. **繋がった地面の抽出**: 画面中央最下部からのflood fillで走行可能領域を特定
5. **進路分析**: 検出された道の中心線を追跡し、進行方向を決定
6. **制御値計算**: 方向と角度からステアリングとスロットルを計算

### 出力値

- **steering**: -1.0（左最大）〜 1.0（右最大）
- **throttle**: 0.0（停止）〜 1.0（最大速度）
