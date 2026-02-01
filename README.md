# 自律走行ミニカー用 AI モデル

このプロジェクトは、自律走行ミニカーのカメラ画像から以下の情報を予測するAIモデルを提供します：

## 予測する情報

1. **侵入方向** (Direction)
   - `left`: 左に侵入している
   - `center`: 中央にいる
   - `right`: 右に侵入している

2. **カーブ侵入度** (Curve Entry)
   - 0.0 〜 1.0 の連続値
   - 0.0 = カーブに入っていない
   - 1.0 = カーブに完全に侵入している

3. **角度** (Angle)
   - -45° 〜 +45° の連続値
   - 負の値 = 左向き
   - 正の値 = 右向き

4. **カーブタイプ** (Curve Type)
   - `straight`: 直線
   - `gentle`: 緩やかなカーブ
   - `sharp`: 急カーブ

## ファイル構成

```
ImageValidation/
├── images/              # 画像データ
├── labeling_tool.py     # ラベリングツール（GUI）
├── model.py             # AIモデル定義
├── dataset.py           # データセットクラス
├── train.py             # 学習スクリプト
├── inference.py         # 推論スクリプト
├── labels.json          # ラベルデータ（ラベリング後に生成）
├── requirements.txt     # 依存パッケージ
└── README.md           # このファイル
```

## セットアップ

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. PyTorch (GPU版) のインストール（オプション）

CUDAを使用する場合は、公式サイトから適切なバージョンをインストール：
https://pytorch.org/get-started/locally/

```bash
# 例: CUDA 11.8の場合
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 使い方

### ステップ1: 画像のラベリング

```bash
python labeling_tool.py
```

GUIツールが起動します。以下の操作でラベルを付けてください：

- **方向キー** ← ↑ →: 侵入方向を選択
- **スライダー**: カーブ侵入度と角度を調整
- **D キー** または「保存して次へ」: 現在のラベルを保存して次の画像へ
- **A/F キー**: 前後の画像に移動

ラベルは自動的に `labels.json` に保存されます。

### ステップ2: モデルの学習

```bash
# 基本的な学習
python train.py

# カスタムパラメータで学習
python train.py \
    --images_dir images \
    --labels_file labels.json \
    --model_type resnet \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001 \
    --save_dir checkpoints
```

#### 学習パラメータ

| パラメータ | 説明 | デフォルト |
|-----------|------|-----------|
| `--images_dir` | 画像ディレクトリ | `images` |
| `--labels_file` | ラベルファイル | `labels.json` |
| `--model_type` | モデルタイプ (`resnet` または `simple`) | `resnet` |
| `--epochs` | エポック数 | 50 |
| `--batch_size` | バッチサイズ | 32 |
| `--lr` | 学習率 | 0.001 |
| `--image_size` | 入力画像サイズ | 224 |
| `--save_dir` | チェックポイント保存先 | `checkpoints` |
| `--resume` | 再開するチェックポイント | なし |

### ステップ3: 推論（予測）

```bash
# 単一画像の予測
python inference.py \
    --checkpoint checkpoints/best.pth \
    --image images/100_cam_image_array_.jpg \
    --visualize

# ディレクトリ内の全画像を予測
python inference.py \
    --checkpoint checkpoints/best.pth \
    --images_dir images \
    --output predictions.json
```

## モデルアーキテクチャ

### ResNet モデル（推奨）
- ResNet18 をバックボーンとして使用
- ImageNet で事前学習済みの重みを使用
- 入力サイズ: 224×224
- マルチタスク学習（分類×2 + 回帰×2）

### Simple CNN モデル
- 軽量なカスタムCNN
- リソースが限られた環境向け
- 入力サイズ: 120×160（調整可能）

## 実際の制御への適用

`inference.py` の `MiniCarPredictor.get_steering_command()` メソッドを使用：

```python
from inference import MiniCarPredictor

# モデルを読み込み
predictor = MiniCarPredictor('checkpoints/best.pth')

# 画像からステアリングコマンドを取得
command = predictor.get_steering_command('camera_image.jpg')

print(f"ステアリング: {command['steering']}")  # -1.0 〜 1.0
print(f"推奨速度: {command['recommended_speed']}")  # 0.0 〜 1.0
```

## 学習のヒント

1. **データのバランス**: 各カテゴリの画像数をできるだけ均等にする
2. **データ拡張**: 学習時に自動的にデータ拡張が適用されます
3. **早期停止**: 検証損失が改善しなくなったら学習を停止
4. **ハイパーパラメータ**: バッチサイズと学習率を調整

## トラブルシューティング

### CUDA out of memory
- `--batch_size` を小さくする
- `--image_size` を小さくする

### 学習が収束しない
- `--lr` を小さくする
- データのラベリングが正しいか確認

### ラベリングツールが起動しない
- `pip install pillow` で Pillow をインストール
- Tkinter が正しくインストールされているか確認

## ライセンス

このプロジェクトはハッカソン用に作成されました。
