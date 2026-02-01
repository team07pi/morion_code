"""
Dataset v2 - v3ラベル形式対応
paths配列を含むラベル構造に対応
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# 定数
MAX_PATHS = 3

# マッピング
DIRECTION_MAP = {'left': 0, 'straight': 1, 'right': 2}
STAGE_MAP = {
    'not_curve': 0, 
    'before': 1, 
    'entering': 2, 
    'middle': 3, 
    'exiting': 4, 
    'after': 5
}


class PathDatasetV2(Dataset):
    """
    v3形式のラベルに対応したデータセット
    
    ラベル形式:
    {
        "num_paths": 1,
        "paths": [
            {
                "direction": "left",
                "angle": 25.5,
                "stage": "before",
                "distance": 0.5,
                "valid": true
            }
        ],
        "confidence": 0.85
    }
    """
    
    def __init__(self, images_dir, labels_file, image_size=160, augment=False):
        self.images_dir = images_dir
        self.image_size = image_size
        self.augment = augment
        
        # ラベルを読み込む
        with open(labels_file, 'r', encoding='utf-8') as f:
            self.labels = json.load(f)
        
        # 画像ファイルをフィルタリング（ラベルがあるもののみ）
        self.image_files = [
            name for name in self.labels.keys()
            if os.path.exists(os.path.join(images_dir, name))
        ]
        
        print(f"Loaded {len(self.image_files)} labeled images")
        
        # 画像変換
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # 画像を読み込み
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # ラベルを取得
        label = self.labels[img_name]
        
        # 進路数
        num_paths = min(label.get('num_paths', 1), MAX_PATHS)
        
        # 各進路のデータを抽出
        paths = label.get('paths', [])
        
        # 固定長配列に変換
        directions = torch.zeros(MAX_PATHS, dtype=torch.long)
        angles = torch.zeros(MAX_PATHS, dtype=torch.float32)
        stages = torch.zeros(MAX_PATHS, dtype=torch.long)
        distances = torch.zeros(MAX_PATHS, dtype=torch.float32)
        valid = torch.zeros(MAX_PATHS, dtype=torch.float32)
        
        for i, path in enumerate(paths[:MAX_PATHS]):
            if path.get('valid', True):
                directions[i] = DIRECTION_MAP.get(path.get('direction', 'straight'), 1)
                angles[i] = float(path.get('angle', 0)) / 90.0  # 正規化（0-90° → 0-1）
                stages[i] = STAGE_MAP.get(path.get('stage', 'not_curve'), 0)
                distances[i] = float(path.get('distance', 0))
                valid[i] = 1.0
        
        targets = {
            'num_paths': torch.tensor(num_paths, dtype=torch.long),
            'directions': directions,
            'angles': angles,
            'stages': stages,
            'distances': distances,
            'valid': valid
        }
        
        return image, targets
    
    @staticmethod
    def collate_fn(batch):
        """バッチ用のcollate関数"""
        images, targets = zip(*batch)
        
        images = torch.stack(images)
        
        collated_targets = {
            'num_paths': torch.stack([t['num_paths'] for t in targets]),
            'directions': torch.stack([t['directions'] for t in targets]),
            'angles': torch.stack([t['angles'] for t in targets]),
            'stages': torch.stack([t['stages'] for t in targets]),
            'distances': torch.stack([t['distances'] for t in targets]),
            'valid': torch.stack([t['valid'] for t in targets])
        }
        
        return images, collated_targets


def create_dataloaders(images_dir, labels_file, batch_size=32, 
                       image_size=160, val_split=0.2, num_workers=0):
    """データローダーを作成"""
    
    # データセット作成
    full_dataset = PathDatasetV2(images_dir, labels_file, 
                                  image_size=image_size, augment=True)
    
    # 訓練/検証に分割
    n_total = len(full_dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val]
    )
    
    # 検証データはaugmentなし
    val_dataset_no_aug = PathDatasetV2(images_dir, labels_file,
                                        image_size=image_size, augment=False)
    val_indices = val_dataset.indices
    val_dataset = torch.utils.data.Subset(val_dataset_no_aug, val_indices)
    
    print(f"Training samples: {n_train}")
    print(f"Validation samples: {n_val}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=PathDatasetV2.collate_fn,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=PathDatasetV2.collate_fn,
        pin_memory=False
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # テスト
    train_loader, val_loader = create_dataloaders(
        'images', 'pipeline_work/labels.json', batch_size=4
    )
    
    for images, targets in train_loader:
        print(f"Images: {images.shape}")
        print(f"Num paths: {targets['num_paths']}")
        print(f"Directions: {targets['directions']}")
        print(f"Angles: {targets['angles']}")
        print(f"Stages: {targets['stages']}")
        print(f"Valid: {targets['valid']}")
        break
