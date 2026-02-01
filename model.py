"""
自律走行ミニカー用AIモデル

このモデルは画像から以下を予測します：
- 侵入方向 (分類: left/center/right)
- カーブ侵入度 (回帰: 0.0 - 1.0)
- 角度 (回帰: -45 〜 +45度)
- カーブタイプ (分類: straight/gentle/sharp)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MiniCarVisionModel(nn.Module):
    """
    マルチタスク学習モデル
    ResNet18をバックボーンとして使用し、複数の出力を同時に予測
    """
    
    def __init__(self, pretrained=True):
        super(MiniCarVisionModel, self).__init__()
        
        # ResNet18をバックボーンとして使用
        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        
        # 最後のFC層を除去
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # 共通の特徴抽出層
        self.shared_fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 侵入方向予測ヘッド (分類: 3クラス)
        self.direction_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # left, center, right
        )
        
        # カーブ侵入度予測ヘッド (回帰: 0-1)
        self.curve_entry_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 0-1に正規化
        )
        
        # 角度予測ヘッド (回帰: -45 ~ 45)
        self.angle_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()  # -1 ~ 1 に正規化、後で45を掛ける
        )
        
        # カーブタイプ予測ヘッド (分類: 3クラス)
        self.curve_type_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # straight, gentle, sharp
        )
    
    def forward(self, x):
        # バックボーンで特徴抽出
        features = self.backbone(x)
        
        # 共通層
        shared = self.shared_fc(features)
        
        # 各ヘッドで予測
        direction = self.direction_head(shared)
        curve_entry = self.curve_entry_head(shared)
        angle = self.angle_head(shared) * 45  # -45 ~ 45にスケール
        curve_type = self.curve_type_head(shared)
        
        return {
            'direction': direction,
            'curve_entry': curve_entry.squeeze(-1),
            'angle': angle.squeeze(-1),
            'curve_type': curve_type
        }


class SimpleCNNModel(nn.Module):
    """
    軽量なCNNモデル（リソースが限られている場合用）
    """
    
    def __init__(self, input_size=(120, 160)):
        super(SimpleCNNModel, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # Conv1: 3 -> 24
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            
            # Conv2: 24 -> 36
            nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(36),
            nn.ReLU(),
            
            # Conv3: 36 -> 48
            nn.Conv2d(36, 48, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            
            # Conv4: 48 -> 64
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # Conv5: 64 -> 64
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        
        # 出力サイズを計算
        self.flatten_size = self._get_flatten_size(input_size)
        
        # 全結合層
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 出力ヘッド
        self.direction_head = nn.Linear(128, 3)
        self.curve_entry_head = nn.Sequential(
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self.angle_head = nn.Sequential(
            nn.Linear(128, 1),
            nn.Tanh()
        )
        self.curve_type_head = nn.Linear(128, 3)
    
    def _get_flatten_size(self, input_size):
        """畳み込み層の出力サイズを計算"""
        x = torch.zeros(1, 3, input_size[0], input_size[1])
        x = self.conv_layers(x)
        return x.view(1, -1).size(1)
    
    def forward(self, x):
        features = self.conv_layers(x)
        features = self.fc_layers(features)
        
        direction = self.direction_head(features)
        curve_entry = self.curve_entry_head(features).squeeze(-1)
        angle = self.angle_head(features).squeeze(-1) * 45
        curve_type = self.curve_type_head(features)
        
        return {
            'direction': direction,
            'curve_entry': curve_entry,
            'angle': angle,
            'curve_type': curve_type
        }


class MultiTaskLoss(nn.Module):
    """
    マルチタスク学習用の損失関数
    各タスクの損失を重み付けして合計
    """
    
    def __init__(self, direction_weight=1.0, curve_entry_weight=1.0, 
                 angle_weight=1.0, curve_type_weight=1.0):
        super(MultiTaskLoss, self).__init__()
        
        self.direction_weight = direction_weight
        self.curve_entry_weight = curve_entry_weight
        self.angle_weight = angle_weight
        self.curve_type_weight = curve_type_weight
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
    
    def forward(self, predictions, targets):
        # 侵入方向の損失 (分類)
        direction_loss = self.ce_loss(predictions['direction'], targets['direction'])
        
        # カーブ侵入度の損失 (回帰)
        curve_entry_loss = self.mse_loss(predictions['curve_entry'], targets['curve_entry'])
        
        # 角度の損失 (回帰) - L1損失を使用（外れ値に強い）
        angle_loss = self.l1_loss(predictions['angle'], targets['angle'])
        
        # カーブタイプの損失 (分類)
        curve_type_loss = self.ce_loss(predictions['curve_type'], targets['curve_type'])
        
        # 重み付け合計
        total_loss = (
            self.direction_weight * direction_loss +
            self.curve_entry_weight * curve_entry_loss +
            self.angle_weight * angle_loss / 45.0 +  # 角度を正規化
            self.curve_type_weight * curve_type_loss
        )
        
        return {
            'total': total_loss,
            'direction': direction_loss,
            'curve_entry': curve_entry_loss,
            'angle': angle_loss,
            'curve_type': curve_type_loss
        }


def create_model(model_type='resnet', pretrained=True, input_size=(120, 160)):
    """
    モデルを作成するファクトリー関数
    
    Args:
        model_type: 'resnet' または 'simple'
        pretrained: 事前学習済みの重みを使用するか
        input_size: 入力画像サイズ (height, width)
    
    Returns:
        モデルインスタンス
    """
    if model_type == 'resnet':
        return MiniCarVisionModel(pretrained=pretrained)
    elif model_type == 'simple':
        return SimpleCNNModel(input_size=input_size)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # テスト
    print("Testing MiniCarVisionModel...")
    model = MiniCarVisionModel(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"Direction output shape: {output['direction'].shape}")
    print(f"Curve entry output shape: {output['curve_entry'].shape}")
    print(f"Angle output shape: {output['angle'].shape}")
    print(f"Curve type output shape: {output['curve_type'].shape}")
    
    print("\nTesting SimpleCNNModel...")
    simple_model = SimpleCNNModel(input_size=(120, 160))
    x = torch.randn(2, 3, 120, 160)
    output = simple_model(x)
    print(f"Direction output shape: {output['direction'].shape}")
    print(f"Curve entry output shape: {output['curve_entry'].shape}")
    print(f"Angle output shape: {output['angle'].shape}")
    print(f"Curve type output shape: {output['curve_type'].shape}")
    
    print("\nAll tests passed!")
