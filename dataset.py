"""
データセットクラス
ラベル付けされた画像を読み込み、学習用のデータを提供
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class MiniCarDataset(Dataset):
    """
    自律走行ミニカーのデータセット
    """
    
    # ラベルのマッピング
    DIRECTION_MAP = {'left': 0, 'center': 1, 'right': 2}
    CURVE_TYPE_MAP = {'straight': 0, 'gentle': 1, 'sharp': 2}
    
    def __init__(self, images_dir, labels_file, transform=None, 
                 target_size=(224, 224), augment=False):
        """
        Args:
            images_dir: 画像ディレクトリのパス
            labels_file: ラベルJSONファイルのパス
            transform: カスタム変換（指定しない場合はデフォルト使用）
            target_size: 出力画像サイズ
            augment: データ拡張を行うか
        """
        self.images_dir = images_dir
        self.target_size = target_size
        
        # ラベルを読み込み
        with open(labels_file, 'r', encoding='utf-8') as f:
            self.labels = json.load(f)
        
        # ラベル付けされた画像のみをリストに
        self.image_files = []
        for img_name in self.labels.keys():
            img_path = os.path.join(images_dir, img_name)
            if os.path.exists(img_path):
                self.image_files.append(img_name)
        
        print(f"Loaded {len(self.image_files)} labeled images")
        
        # 変換を設定
        if transform is not None:
            self.transform = transform
        elif augment:
            self.transform = self._get_augmentation_transform()
        else:
            self.transform = self._get_default_transform()
    
    def _get_default_transform(self):
        """デフォルトの変換（学習・推論共通）"""
        return transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _get_augmentation_transform(self):
        """データ拡張付きの変換（学習用）"""
        return transforms.Compose([
            transforms.Resize((int(self.target_size[0] * 1.1), 
                              int(self.target_size[1] * 1.1))),
            transforms.RandomCrop(self.target_size),
            transforms.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2, 
                hue=0.1
            ),
            transforms.RandomAffine(
                degrees=5, 
                translate=(0.05, 0.05),
                scale=(0.95, 1.05)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # 画像を読み込み
        image = Image.open(img_path).convert('RGB')
        
        # 変換を適用
        if self.transform:
            image = self.transform(image)
        
        # ラベルを取得
        label = self.labels[img_name]
        
        # ラベルをテンソルに変換
        direction = self.DIRECTION_MAP.get(label['direction'], 1)
        curve_entry = float(label['curve_entry'])
        angle = float(label['angle'])
        curve_type = self.CURVE_TYPE_MAP.get(label['curve_type'], 0)
        
        targets = {
            'direction': torch.tensor(direction, dtype=torch.long),
            'curve_entry': torch.tensor(curve_entry, dtype=torch.float32),
            'angle': torch.tensor(angle, dtype=torch.float32),
            'curve_type': torch.tensor(curve_type, dtype=torch.long)
        }
        
        return image, targets
    
    @staticmethod
    def collate_fn(batch):
        """バッチ用のカスタムcollate関数"""
        images, targets = zip(*batch)
        
        images = torch.stack(images)
        
        collated_targets = {
            'direction': torch.stack([t['direction'] for t in targets]),
            'curve_entry': torch.stack([t['curve_entry'] for t in targets]),
            'angle': torch.stack([t['angle'] for t in targets]),
            'curve_type': torch.stack([t['curve_type'] for t in targets])
        }
        
        return images, collated_targets


def create_data_loaders(images_dir, labels_file, batch_size=32, 
                       val_split=0.2, target_size=(224, 224),
                       num_workers=0, seed=42):
    """
    学習用と検証用のデータローダーを作成
    
    Args:
        images_dir: 画像ディレクトリ
        labels_file: ラベルファイル
        batch_size: バッチサイズ
        val_split: 検証データの割合
        target_size: 画像サイズ
        num_workers: データ読み込みワーカー数
        seed: ランダムシード
    
    Returns:
        train_loader, val_loader
    """
    # フルデータセットを作成
    full_dataset = MiniCarDataset(
        images_dir, labels_file, 
        target_size=target_size, 
        augment=False
    )
    
    # データを分割
    n_val = int(len(full_dataset) * val_split)
    n_train = len(full_dataset) - n_val
    
    torch.manual_seed(seed)
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val]
    )
    
    # 学習データにはデータ拡張を適用
    train_transform = transforms.Compose([
        transforms.Resize((int(target_size[0] * 1.1), 
                          int(target_size[1] * 1.1))),
        transforms.RandomCrop(target_size),
        transforms.ColorJitter(
            brightness=0.2, 
            contrast=0.2, 
            saturation=0.2, 
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 学習データセットを再作成（データ拡張付き）
    train_full = MiniCarDataset(
        images_dir, labels_file,
        transform=train_transform,
        target_size=target_size
    )
    
    # 同じインデックスで分割
    train_indices = train_dataset.indices
    val_indices = val_dataset.indices
    
    train_subset = torch.utils.data.Subset(train_full, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)
    
    # データローダーを作成
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=MiniCarDataset.collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=MiniCarDataset.collate_fn,
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")
    
    return train_loader, val_loader


def get_inference_transform(target_size=(224, 224)):
    """推論時の画像変換を取得"""
    return transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


if __name__ == "__main__":
    # テスト
    print("Testing MiniCarDataset...")
    
    # ダミーのラベルファイルが存在するかチェック
    if os.path.exists("labels.json"):
        dataset = MiniCarDataset("images", "labels.json")
        print(f"Dataset size: {len(dataset)}")
        
        if len(dataset) > 0:
            image, targets = dataset[0]
            print(f"Image shape: {image.shape}")
            print(f"Targets: {targets}")
    else:
        print("labels.json not found. Run labeling_tool.py first to create labels.")
