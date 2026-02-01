"""
Training Script v2 - v3ラベル形式対応
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from datetime import datetime

from dataset_v2 import create_dataloaders, MAX_PATHS
from model_v2 import SimplifiedPathModel


def train_epoch(model, train_loader, optimizer, device):
    """1エポックの訓練"""
    model.train()
    
    total_loss = 0
    direction_correct = 0
    stage_correct = 0
    total_samples = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, targets in pbar:
        images = images.to(device)
        
        # ターゲットをデバイスに移動
        for k in targets:
            targets[k] = targets[k].to(device)
        
        optimizer.zero_grad()
        
        # 順伝播
        outputs = model(images)
        
        # 損失計算
        loss = compute_loss(outputs, targets)
        
        # 逆伝播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # 精度計算（最初の進路のみ）
        batch_size = images.size(0)
        total_samples += batch_size
        
        # Direction精度（paths[0]から取得）
        pred_dir = outputs['paths'][0]['direction'].argmax(dim=1)
        true_dir = targets['directions'][:, 0]
        direction_correct += (pred_dir == true_dir).sum().item()
        
        # Stage精度
        pred_stage = outputs['paths'][0]['stage'].argmax(dim=1)
        true_stage = targets['stages'][:, 0]
        stage_correct += (pred_stage == true_stage).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dir_acc': f'{direction_correct/total_samples*100:.1f}%',
            'stage_acc': f'{stage_correct/total_samples*100:.1f}%'
        })
    
    avg_loss = total_loss / len(train_loader)
    dir_acc = direction_correct / total_samples
    stage_acc = stage_correct / total_samples
    
    return avg_loss, dir_acc, stage_acc


def validate(model, val_loader, device):
    """検証"""
    model.eval()
    
    total_loss = 0
    direction_correct = 0
    stage_correct = 0
    total_angle_error = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            
            for k in targets:
                targets[k] = targets[k].to(device)
            
            outputs = model(images)
            loss = compute_loss(outputs, targets)
            
            total_loss += loss.item()
            
            batch_size = images.size(0)
            total_samples += batch_size
            
            # Direction精度（paths[0]から取得）
            pred_dir = outputs['paths'][0]['direction'].argmax(dim=1)
            true_dir = targets['directions'][:, 0]
            direction_correct += (pred_dir == true_dir).sum().item()
            
            # Stage精度
            pred_stage = outputs['paths'][0]['stage'].argmax(dim=1)
            true_stage = targets['stages'][:, 0]
            stage_correct += (pred_stage == true_stage).sum().item()
            
            # Angle誤差（正規化値）
            pred_angle = outputs['paths'][0]['angle'].squeeze()
            true_angle = targets['angles'][:, 0]
            total_angle_error += torch.abs(pred_angle - true_angle).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    dir_acc = direction_correct / total_samples
    stage_acc = stage_correct / total_samples
    avg_angle_error = total_angle_error / total_samples * 90  # 度に戻す
    
    return avg_loss, dir_acc, stage_acc, avg_angle_error


def compute_loss(outputs, targets):
    """損失計算"""
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    
    total_loss = 0
    
    # 各進路について（outputs['paths']はリスト形式）
    for i in range(MAX_PATHS):
        valid_mask = targets['valid'][:, i] > 0.5
        
        if valid_mask.sum() == 0:
            continue
        
        path_out = outputs['paths'][i]
        
        # Direction損失
        pred_dir = path_out['direction']
        true_dir = targets['directions'][:, i]
        loss_dir = ce_loss(pred_dir[valid_mask], true_dir[valid_mask])
        
        # Stage損失
        pred_stage = path_out['stage']
        true_stage = targets['stages'][:, i]
        loss_stage = ce_loss(pred_stage[valid_mask], true_stage[valid_mask])
        
        # Angle損失
        pred_angle = path_out['angle'].squeeze()
        true_angle = targets['angles'][:, i]
        loss_angle = mse_loss(pred_angle[valid_mask], true_angle[valid_mask])
        
        # Distance損失
        pred_dist = path_out['distance'].squeeze()
        true_dist = targets['distances'][:, i]
        loss_dist = mse_loss(pred_dist[valid_mask], true_dist[valid_mask])
        
        # 重み付け
        total_loss += loss_dir * 1.0
        total_loss += loss_stage * 0.5
        total_loss += loss_angle * 2.0
        total_loss += loss_dist * 0.5
    
    # Num paths損失
    pred_num = outputs['num_paths']
    true_num = targets['num_paths']
    loss_num = ce_loss(pred_num, true_num)
    total_loss += loss_num * 0.3
    
    return total_loss


def main():
    parser = argparse.ArgumentParser(description='Train Path Analysis Model v2')
    parser.add_argument('--images_dir', type=str, default='images')
    parser.add_argument('--labels_file', type=str, default='pipeline_work/labels.json')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--image_size', type=int, default=160)
    parser.add_argument('--save_dir', type=str, default='pipeline_work')
    
    args = parser.parse_args()
    
    # デバイス
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # データローダー
    print("\nLoading data...")
    train_loader, val_loader = create_dataloaders(
        args.images_dir, args.labels_file,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=0
    )
    
    # モデル
    print("\nCreating model...")
    model = SimplifiedPathModel().to(device)
    
    # オプティマイザ
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3)
    
    # 学習
    print(f"\nStarting training for {args.epochs} epochs...")
    
    best_val_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print('='*60)
        
        # 訓練
        train_loss, train_dir_acc, train_stage_acc = train_epoch(
            model, train_loader, optimizer, device
        )
        
        # 検証
        val_loss, val_dir_acc, val_stage_acc, val_angle_error = validate(
            model, val_loader, device
        )
        
        print(f"\nTrain Loss: {train_loss:.4f}, Dir Acc: {train_dir_acc*100:.1f}%, Stage Acc: {train_stage_acc*100:.1f}%")
        print(f"Val Loss: {val_loss:.4f}, Dir Acc: {val_dir_acc*100:.1f}%, Stage Acc: {val_stage_acc*100:.1f}%, Angle Error: {val_angle_error:.1f}°")
        
        # 学習率調整
        scheduler.step(val_loss)
        
        # ベストモデル保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_dir_acc': val_dir_acc,
                'val_stage_acc': val_stage_acc
            }, best_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
    
    # 最終モデル保存
    final_path = os.path.join(args.save_dir, 'final_model.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, final_path)
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"Best model saved to: {os.path.join(args.save_dir, 'best_model.pth')}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print('='*60)


if __name__ == "__main__":
    main()
