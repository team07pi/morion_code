"""
モデル定義 v2
新しい指標に対応:
- 進路の数（分岐点）: 1, 2, 3
- 各進路のカーブ方向: left, straight, right
- 各進路のカーブ角度: 0° ~ 120°
- 各進路のカーブ段階: before, entering, middle, exiting, after, not_curve
- 各進路のカーブ距離: 0 ~ 1 (正規化距離) または -1 (カーブ中)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# 最大進路数
MAX_PATHS = 3

# ラベルマッピング
CURVE_DIRECTION = ['left', 'straight', 'right']
CURVE_STAGE = ['before', 'entering', 'middle', 'exiting', 'after', 'not_curve']


class PathAnalysisModel(nn.Module):
    """
    進路分析モデル
    
    出力:
    - num_paths: 進路の数 (1, 2, 3のクラス分類)
    - path_info: 各進路の情報 (最大3進路分)
        - curve_direction: カーブ方向 (3クラス: left, straight, right)
        - curve_angle: カーブ角度 (回帰: 0-120度)
        - curve_stage: カーブ段階 (6クラス)
        - curve_distance: カーブまでの距離 (回帰: 0-1, -1=カーブ中)
    """
    
    def __init__(self, backbone='resnet18', pretrained=True):
        super().__init__()
        
        # バックボーン（特徴抽出）
        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # 共有特徴層
        self.shared_fc = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # 進路数の予測（1, 2, 3）
        self.num_paths_head = nn.Linear(256, 3)
        
        # 各進路用のヘッド（最大3進路）
        self.path_heads = nn.ModuleList([
            PathHead(256) for _ in range(MAX_PATHS)
        ])
    
    def forward(self, x):
        # 特徴抽出
        features = self.backbone(x)
        shared = self.shared_fc(features)
        
        # 進路数を予測
        num_paths_logits = self.num_paths_head(shared)
        
        # 各進路の情報を予測
        path_outputs = []
        for i in range(MAX_PATHS):
            path_out = self.path_heads[i](shared)
            path_outputs.append(path_out)
        
        return {
            'num_paths': num_paths_logits,  # [batch, 3]
            'paths': path_outputs  # list of dicts, length=3
        }


class PathHead(nn.Module):
    """各進路の情報を予測するヘッド"""
    
    def __init__(self, input_dim):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # カーブ方向 (3クラス: left, straight, right)
        self.direction_head = nn.Linear(128, 3)
        
        # カーブ角度 (回帰: 0-120度)
        self.angle_head = nn.Linear(128, 1)
        
        # カーブ段階 (6クラス)
        self.stage_head = nn.Linear(128, 6)
        
        # カーブ距離 (回帰: 0-1)
        self.distance_head = nn.Linear(128, 1)
        
        # 進路が有効かどうか (2クラス: invalid, valid)
        self.valid_head = nn.Linear(128, 2)
    
    def forward(self, x):
        features = self.fc(x)
        
        return {
            'direction': self.direction_head(features),  # [batch, 3]
            'angle': self.angle_head(features),  # [batch, 1]
            'stage': self.stage_head(features),  # [batch, 6]
            'distance': self.distance_head(features),  # [batch, 1]
            'valid': self.valid_head(features),  # [batch, 2]
        }


class SimplifiedPathModel(nn.Module):
    """
    軽量版の進路分析モデル（学習が速い）
    """
    
    def __init__(self, input_size=(120, 160)):
        super().__init__()
        
        # CNN特徴抽出
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.flatten_size = 256 * 4 * 4
        
        # 共有FC層
        self.shared_fc = nn.Sequential(
            nn.Linear(self.flatten_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        
        # 進路数
        self.num_paths_head = nn.Linear(256, 3)
        
        # 各進路用ヘッド
        self.path_heads = nn.ModuleList([
            PathHead(256) for _ in range(MAX_PATHS)
        ])
    
    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)
        shared = self.shared_fc(features)
        
        num_paths_logits = self.num_paths_head(shared)
        
        path_outputs = []
        for i in range(MAX_PATHS):
            path_out = self.path_heads[i](shared)
            path_outputs.append(path_out)
        
        return {
            'num_paths': num_paths_logits,
            'paths': path_outputs
        }


class PathAnalysisLoss(nn.Module):
    """
    進路分析用の損失関数
    """
    
    def __init__(self, weights=None):
        super().__init__()
        
        self.weights = weights or {
            'num_paths': 1.0,
            'direction': 1.0,
            'angle': 0.5,
            'stage': 1.0,
            'distance': 0.5,
            'valid': 0.5,
        }
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()
    
    def forward(self, outputs, targets):
        losses = {}
        
        # 進路数の損失
        losses['num_paths'] = self.ce_loss(
            outputs['num_paths'], 
            targets['num_paths']
        ) * self.weights['num_paths']
        
        # 各進路の損失
        path_losses = {
            'direction': 0.0,
            'angle': 0.0,
            'stage': 0.0,
            'distance': 0.0,
            'valid': 0.0,
        }
        
        num_paths = targets['num_paths']  # [batch]
        batch_size = num_paths.size(0)
        
        for path_idx in range(MAX_PATHS):
            path_out = outputs['paths'][path_idx]
            path_target = targets['paths'][path_idx]
            
            # この進路が有効なサンプルのマスク
            valid_mask = (num_paths > path_idx).float()
            
            if valid_mask.sum() > 0:
                # 有効な進路の損失のみ計算
                
                # 方向
                dir_loss = self.ce_loss(path_out['direction'], path_target['direction'])
                path_losses['direction'] += dir_loss * valid_mask.mean()
                
                # 角度
                angle_loss = self.smooth_l1(
                    path_out['angle'].squeeze(-1), 
                    path_target['angle']
                )
                path_losses['angle'] += angle_loss * valid_mask.mean()
                
                # 段階
                stage_loss = self.ce_loss(path_out['stage'], path_target['stage'])
                path_losses['stage'] += stage_loss * valid_mask.mean()
                
                # 距離
                dist_loss = self.smooth_l1(
                    path_out['distance'].squeeze(-1),
                    path_target['distance']
                )
                path_losses['distance'] += dist_loss * valid_mask.mean()
                
                # 有効性
                valid_loss = self.ce_loss(path_out['valid'], path_target['valid'])
                path_losses['valid'] += valid_loss
        
        # 進路損失を平均化
        for key in path_losses:
            losses[key] = path_losses[key] / MAX_PATHS * self.weights[key]
        
        # 合計損失
        losses['total'] = sum(losses.values())
        
        return losses


def create_path_model(model_type='simple', input_size=(120, 160)):
    """モデル作成ファクトリ"""
    if model_type == 'resnet':
        return PathAnalysisModel(backbone='resnet18', pretrained=True)
    else:
        return SimplifiedPathModel(input_size=input_size)


# テスト
if __name__ == "__main__":
    print("Testing PathAnalysisModel...")
    
    # ResNetモデル
    model = PathAnalysisModel()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    
    print(f"num_paths shape: {out['num_paths'].shape}")  # [2, 3]
    print(f"Number of path outputs: {len(out['paths'])}")  # 3
    for i, path in enumerate(out['paths']):
        print(f"Path {i}:")
        for key, val in path.items():
            print(f"  {key}: {val.shape}")
    
    print("\nTesting SimplifiedPathModel...")
    
    model2 = SimplifiedPathModel(input_size=(120, 160))
    x2 = torch.randn(2, 3, 120, 160)
    out2 = model2(x2)
    
    print(f"num_paths shape: {out2['num_paths'].shape}")
    print(f"Number of path outputs: {len(out2['paths'])}")
    
    print("\n✓ All tests passed!")
