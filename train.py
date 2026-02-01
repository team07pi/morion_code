"""
モデルの学習スクリプト
"""

import os
import argparse
import json
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import create_model, MultiTaskLoss
from dataset import create_data_loaders


def train_epoch(model, train_loader, criterion, optimizer, device):
    """1エポックの学習"""
    model.train()
    running_losses = {
        'total': 0.0, 'direction': 0.0, 
        'curve_entry': 0.0, 'angle': 0.0, 'curve_type': 0.0
    }
    
    correct_direction = 0
    correct_curve_type = 0
    total_samples = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, targets in pbar:
        # デバイスに転送
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        
        # 勾配をリセット
        optimizer.zero_grad()
        
        # 順伝播
        outputs = model(images)
        
        # 損失計算
        losses = criterion(outputs, targets)
        
        # 逆伝播
        losses['total'].backward()
        
        # 勾配クリッピング
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 統計を更新
        batch_size = images.size(0)
        for key in running_losses:
            running_losses[key] += losses[key].item() * batch_size
        
        # 精度計算
        _, pred_dir = outputs['direction'].max(1)
        correct_direction += pred_dir.eq(targets['direction']).sum().item()
        
        _, pred_curve = outputs['curve_type'].max(1)
        correct_curve_type += pred_curve.eq(targets['curve_type']).sum().item()
        
        total_samples += batch_size
        
        # プログレスバーを更新
        pbar.set_postfix({
            'loss': f"{losses['total'].item():.4f}",
            'dir_acc': f"{100. * correct_direction / total_samples:.1f}%"
        })
    
    # 平均を計算
    avg_losses = {k: v / total_samples for k, v in running_losses.items()}
    avg_losses['direction_acc'] = 100. * correct_direction / total_samples
    avg_losses['curve_type_acc'] = 100. * correct_curve_type / total_samples
    
    return avg_losses


def validate(model, val_loader, criterion, device):
    """検証"""
    model.eval()
    running_losses = {
        'total': 0.0, 'direction': 0.0, 
        'curve_entry': 0.0, 'angle': 0.0, 'curve_type': 0.0
    }
    
    correct_direction = 0
    correct_curve_type = 0
    total_samples = 0
    
    angle_errors = []
    curve_entry_errors = []
    
    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}
            
            outputs = model(images)
            losses = criterion(outputs, targets)
            
            batch_size = images.size(0)
            for key in running_losses:
                running_losses[key] += losses[key].item() * batch_size
            
            # 精度計算
            _, pred_dir = outputs['direction'].max(1)
            correct_direction += pred_dir.eq(targets['direction']).sum().item()
            
            _, pred_curve = outputs['curve_type'].max(1)
            correct_curve_type += pred_curve.eq(targets['curve_type']).sum().item()
            
            total_samples += batch_size
            
            # 回帰の誤差
            angle_errors.extend(
                (outputs['angle'] - targets['angle']).abs().cpu().numpy()
            )
            curve_entry_errors.extend(
                (outputs['curve_entry'] - targets['curve_entry']).abs().cpu().numpy()
            )
    
    # 平均を計算
    avg_losses = {k: v / total_samples for k, v in running_losses.items()}
    avg_losses['direction_acc'] = 100. * correct_direction / total_samples
    avg_losses['curve_type_acc'] = 100. * correct_curve_type / total_samples
    avg_losses['angle_mae'] = sum(angle_errors) / len(angle_errors)
    avg_losses['curve_entry_mae'] = sum(curve_entry_errors) / len(curve_entry_errors)
    
    return avg_losses


def save_checkpoint(model, optimizer, epoch, losses, save_dir, is_best=False):
    """チェックポイントを保存"""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses
    }
    
    # 最新のチェックポイント
    torch.save(checkpoint, os.path.join(save_dir, 'latest.pth'))
    
    # 最良のチェックポイント
    if is_best:
        torch.save(checkpoint, os.path.join(save_dir, 'best.pth'))
    
    # エポックごとのチェックポイント（5エポックごと）
    if (epoch + 1) % 5 == 0:
        torch.save(checkpoint, os.path.join(save_dir, f'epoch_{epoch+1}.pth'))


def plot_training_history(history, save_path):
    """学習履歴をプロット"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Total Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    
    # Direction Accuracy
    axes[0, 1].plot(epochs, history['train_dir_acc'], 'b-', label='Train')
    axes[0, 1].plot(epochs, history['val_dir_acc'], 'r-', label='Val')
    axes[0, 1].set_title('Direction Accuracy (%)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    
    # Curve Type Accuracy
    axes[0, 2].plot(epochs, history['train_curve_acc'], 'b-', label='Train')
    axes[0, 2].plot(epochs, history['val_curve_acc'], 'r-', label='Val')
    axes[0, 2].set_title('Curve Type Accuracy (%)')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].legend()
    
    # Angle MAE
    axes[1, 0].plot(epochs, history['val_angle_mae'], 'r-')
    axes[1, 0].set_title('Angle MAE (degrees)')
    axes[1, 0].set_xlabel('Epoch')
    
    # Curve Entry MAE
    axes[1, 1].plot(epochs, history['val_curve_entry_mae'], 'r-')
    axes[1, 1].set_title('Curve Entry MAE')
    axes[1, 1].set_xlabel('Epoch')
    
    # Learning Rate
    if 'lr' in history:
        axes[1, 2].plot(epochs, history['lr'], 'g-')
        axes[1, 2].set_title('Learning Rate')
        axes[1, 2].set_xlabel('Epoch')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train MiniCar Vision Model')
    parser.add_argument('--images_dir', type=str, default='images',
                        help='Path to images directory')
    parser.add_argument('--labels_file', type=str, default='labels.json',
                        help='Path to labels file')
    parser.add_argument('--model_type', type=str, default='resnet',
                        choices=['resnet', 'simple'],
                        help='Model type')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    
    args = parser.parse_args()
    
    # デバイスを設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # データローダーを作成
    print("\nLoading data...")
    target_size = (args.image_size, args.image_size)
    train_loader, val_loader = create_data_loaders(
        args.images_dir, args.labels_file,
        batch_size=args.batch_size,
        target_size=target_size,
        num_workers=args.num_workers
    )
    
    # モデルを作成
    print(f"\nCreating {args.model_type} model...")
    model = create_model(
        model_type=args.model_type,
        pretrained=True,
        input_size=target_size if args.model_type == 'simple' else None
    )
    model = model.to(device)
    
    # 損失関数とオプティマイザ
    criterion = MultiTaskLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # 学習履歴
    history = {
        'train_loss': [], 'val_loss': [],
        'train_dir_acc': [], 'val_dir_acc': [],
        'train_curve_acc': [], 'val_curve_acc': [],
        'val_angle_mae': [], 'val_curve_entry_mae': [],
        'lr': []
    }
    
    start_epoch = 0
    best_val_loss = float('inf')
    
    # チェックポイントから再開
    if args.resume:
        print(f"\nResuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")
    
    # 学習ループ
    print(f"\nStarting training for {args.epochs} epochs...")
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")
        
        # 学習
        train_losses = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 検証
        val_losses = validate(model, val_loader, criterion, device)
        
        # 学習率スケジューラを更新
        scheduler.step(val_losses['total'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # 履歴を更新（float32をPythonのfloatに変換）
        history['train_loss'].append(float(train_losses['total']))
        history['val_loss'].append(float(val_losses['total']))
        history['train_dir_acc'].append(float(train_losses['direction_acc']))
        history['val_dir_acc'].append(float(val_losses['direction_acc']))
        history['train_curve_acc'].append(float(train_losses['curve_type_acc']))
        history['val_curve_acc'].append(float(val_losses['curve_type_acc']))
        history['val_angle_mae'].append(float(val_losses['angle_mae']))
        history['val_curve_entry_mae'].append(float(val_losses['curve_entry_mae']))
        history['lr'].append(float(current_lr))
        
        # 結果を表示
        print(f"\nTrain - Loss: {train_losses['total']:.4f}, "
              f"Dir Acc: {train_losses['direction_acc']:.2f}%, "
              f"Curve Acc: {train_losses['curve_type_acc']:.2f}%")
        print(f"Val   - Loss: {val_losses['total']:.4f}, "
              f"Dir Acc: {val_losses['direction_acc']:.2f}%, "
              f"Curve Acc: {val_losses['curve_type_acc']:.2f}%")
        print(f"Val   - Angle MAE: {val_losses['angle_mae']:.2f}°, "
              f"Curve Entry MAE: {val_losses['curve_entry_mae']:.4f}")
        print(f"LR: {current_lr:.6f}")
        
        # チェックポイントを保存
        is_best = val_losses['total'] < best_val_loss
        if is_best:
            best_val_loss = val_losses['total']
            print("New best model!")
        
        save_checkpoint(
            model, optimizer, epoch,
            {'train': train_losses, 'val': val_losses},
            args.save_dir, is_best
        )
        
        # 学習履歴をプロット
        plot_training_history(history, os.path.join(args.save_dir, 'training_history.png'))
        
        # 履歴をJSONで保存
        with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)
    
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
