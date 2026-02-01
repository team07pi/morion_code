"""
教師なし学習パイプライン

1. 自動ラベリング: 画像処理でラベルを自動生成
2. 自動学習: 生成されたラベルでモデルを学習
3. 評価サンプリング: ランダム画像を抽出して予測を表示
4. ユーザー評価: ユーザーがスコアを入力
5. 必要なら再学習

このサイクルを繰り返すことで、教師なしでモデルを改善できます。
"""

import os
import sys
import json
import random
import argparse
import shutil
from datetime import datetime

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from auto_labeler import AutoLabeler
from model import SimpleCNNModel, MiniCarVisionModel, MultiTaskLoss
from dataset import MiniCarDataset
from inference import MiniCarPredictor


class UnsupervisedLearningPipeline:
    """
    教師なし学習パイプライン
    """
    
    def __init__(self, images_dir='images', work_dir='unsupervised_work'):
        """
        Args:
            images_dir: 画像ディレクトリ
            work_dir: 作業ディレクトリ
        """
        self.images_dir = images_dir
        self.work_dir = work_dir
        
        # 作業ディレクトリ構造を作成
        self.labels_dir = os.path.join(work_dir, 'labels')
        self.checkpoints_dir = os.path.join(work_dir, 'checkpoints')
        self.evaluation_dir = os.path.join(work_dir, 'evaluation')
        self.history_file = os.path.join(work_dir, 'training_history.json')
        
        os.makedirs(self.labels_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.evaluation_dir, exist_ok=True)
        
        # 学習履歴
        self.history = self._load_history()
        
        # モデル設定
        self.model_type = 'simple'
        self.image_size = 120
        self.batch_size = 32
        self.epochs = 10
        
        # 自動ラベラー
        self.auto_labeler = AutoLabeler()
        
        # 予測器（後で初期化）
        self.predictor = None
    
    def _load_history(self):
        """学習履歴を読み込む"""
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                return json.load(f)
        return {
            'iterations': [],
            'evaluations': [],
            'total_iterations': 0
        }
    
    def _save_history(self):
        """学習履歴を保存"""
        with open(self.history_file, 'w') as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
    
    def _train_model_internal(self, model, train_loader, val_loader, epochs, lr, device, checkpoint_dir):
        """
        内部学習関数
        """
        from tqdm import tqdm
        
        criterion = MultiTaskLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # 学習フェーズ
            model.train()
            train_loss = 0.0
            correct_dir = 0
            total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for images, targets in pbar:
                images = images.to(device)
                targets = {k: v.to(device) for k, v in targets.items()}
                
                optimizer.zero_grad()
                outputs = model(images)
                losses = criterion(outputs, targets)
                losses['total'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += losses['total'].item() * images.size(0)
                _, pred = outputs['direction'].max(1)
                correct_dir += pred.eq(targets['direction']).sum().item()
                total += images.size(0)
                
                pbar.set_postfix({
                    'loss': f"{losses['total'].item():.4f}",
                    'acc': f"{100.*correct_dir/total:.1f}%"
                })
            
            train_loss /= total
            train_acc = 100. * correct_dir / total
            
            # 検証フェーズ
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(device)
                    targets = {k: v.to(device) for k, v in targets.items()}
                    
                    outputs = model(images)
                    losses = criterion(outputs, targets)
                    
                    val_loss += losses['total'].item() * images.size(0)
                    _, pred = outputs['direction'].max(1)
                    val_correct += pred.eq(targets['direction']).sum().item()
                    val_total += images.size(0)
            
            val_loss /= val_total
            val_acc = 100. * val_correct / val_total
            
            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Acc={train_acc:.1f}% | "
                  f"Val Loss={val_loss:.4f}, Acc={val_acc:.1f}%")
            
            scheduler.step(val_loss)
            
            # ベストモデルを保存
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                }, os.path.join(checkpoint_dir, 'best.pth'))
            
            # 最新モデルを保存
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))
        
        print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    
    def step1_auto_label(self, force=False):
        """
        ステップ1: 自動ラベリング
        
        Args:
            force: 既存ラベルがあっても再生成するか
        """
        print("\n" + "="*60)
        print("Step 1: Auto-Labeling")
        print("="*60)
        
        labels_file = os.path.join(self.labels_dir, 'labels_auto.json')
        
        if os.path.exists(labels_file) and not force:
            print(f"Using existing labels: {labels_file}")
            with open(labels_file, 'r') as f:
                labels = json.load(f)
            print(f"Total labels: {len(labels)}")
            return labels_file
        
        print("Generating auto-labels using image processing...")
        labels = self.auto_labeler.process_directory(
            self.images_dir, 
            labels_file,
            show_progress=True
        )
        
        return labels_file
    
    def step2_train(self, labels_file, resume=True):
        """
        ステップ2: モデル学習
        
        Args:
            labels_file: ラベルファイルパス
            resume: 前回のチェックポイントから再開するか
        """
        print("\n" + "="*60)
        print("Step 2: Training Model")
        print("="*60)
        
        iteration = self.history['total_iterations'] + 1
        checkpoint_prefix = f"iter{iteration:03d}"
        
        # チェックポイントディレクトリ
        iter_checkpoint_dir = os.path.join(self.checkpoints_dir, checkpoint_prefix)
        os.makedirs(iter_checkpoint_dir, exist_ok=True)
        
        # 前回のベストモデルがあれば使用
        prev_checkpoint = None
        if resume and iteration > 1:
            prev_dir = os.path.join(self.checkpoints_dir, f"iter{iteration-1:03d}")
            prev_best = os.path.join(prev_dir, 'best.pth')
            if os.path.exists(prev_best):
                prev_checkpoint = prev_best
                print(f"Resuming from: {prev_checkpoint}")
        
        # データセット作成（データ拡張あり）
        dataset = MiniCarDataset(
            images_dir=self.images_dir,
            labels_file=labels_file,
            target_size=(self.image_size, self.image_size),
            augment=True
        )
        
        if len(dataset) == 0:
            print("ERROR: No valid samples in dataset!")
            return None
        
        print(f"Dataset size: {len(dataset)}")
        
        # データ分割
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        # データローダー
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=0, collate_fn=MiniCarDataset.collate_fn
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=0, collate_fn=MiniCarDataset.collate_fn
        )
        
        # モデル作成
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if self.model_type == 'resnet':
            model = MiniCarVisionModel().to(device)
        else:
            model = SimpleCNNModel(input_size=(self.image_size, self.image_size)).to(device)
        
        # 前回のモデルから重みをロード
        if prev_checkpoint:
            checkpoint = torch.load(prev_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        # 学習を実行
        self._train_model_internal(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=self.epochs,
            lr=0.001 if iteration == 1 else 0.0005,
            device=device,
            checkpoint_dir=iter_checkpoint_dir
        )
        
        # 履歴を更新
        self.history['total_iterations'] = iteration
        self.history['iterations'].append({
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'dataset_size': len(dataset),
            'epochs': self.epochs,
            'checkpoint_dir': iter_checkpoint_dir
        })
        self._save_history()
        
        # 予測器を更新
        best_checkpoint = os.path.join(iter_checkpoint_dir, 'best.pth')
        self.predictor = MiniCarPredictor(
            checkpoint_path=best_checkpoint,
            model_type=self.model_type,
            device=device,
            image_size=self.image_size
        )
        
        print(f"\nIteration {iteration} training completed!")
        return best_checkpoint
    
    def step3_evaluate_samples(self, n_samples=10):
        """
        ステップ3: ランダムサンプルで評価
        
        Args:
            n_samples: 評価するサンプル数
        
        Returns:
            評価結果リスト
        """
        print("\n" + "="*60)
        print("Step 3: Evaluate Random Samples")
        print("="*60)
        
        if self.predictor is None:
            # 最新のチェックポイントをロード
            latest_iter = self.history['total_iterations']
            if latest_iter == 0:
                print("ERROR: No trained model found. Run training first.")
                return None
            
            checkpoint_dir = os.path.join(self.checkpoints_dir, f"iter{latest_iter:03d}")
            checkpoint = os.path.join(checkpoint_dir, 'best.pth')
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.predictor = MiniCarPredictor(
                checkpoint_path=checkpoint,
                model_type=self.model_type,
                device=device,
                image_size=self.image_size
            )
        
        # ランダムに画像を選択
        import glob
        image_files = glob.glob(os.path.join(self.images_dir, "*.jpg"))
        samples = random.sample(image_files, min(n_samples, len(image_files)))
        
        # 評価ディレクトリをクリア
        eval_iter_dir = os.path.join(
            self.evaluation_dir, 
            f"iter{self.history['total_iterations']:03d}"
        )
        os.makedirs(eval_iter_dir, exist_ok=True)
        
        # 各サンプルを予測・可視化
        results = []
        
        for i, img_path in enumerate(samples):
            result = self.predictor.predict(img_path)
            
            # 可視化を保存
            save_path = os.path.join(eval_iter_dir, f"sample_{i+1:02d}.png")
            self.predictor.visualize(img_path, save_path=save_path)
            
            results.append({
                'image': os.path.basename(img_path),
                'prediction': result,
                'save_path': save_path
            })
            
            print(f"\nSample {i+1}/{n_samples}: {os.path.basename(img_path)}")
            print(f"  Direction: {result['direction']} ({result['direction_confidence']:.1%})")
            print(f"  Curve Entry: {result['curve_entry']:.1%}")
            print(f"  Angle: {result['angle']:.1f}°")
            print(f"  Curve Type: {result['curve_type']}")
        
        print(f"\nVisualization saved to: {eval_iter_dir}")
        
        return results
    
    def step4_get_user_score(self):
        """
        ステップ4: ユーザーからスコアを取得
        
        Returns:
            float: 0-10のスコア
        """
        print("\n" + "="*60)
        print("Step 4: User Evaluation")
        print("="*60)
        
        print("\nPlease review the evaluation images and rate the model's accuracy.")
        print("Score scale: 0 (terrible) - 5 (acceptable) - 10 (excellent)")
        
        while True:
            try:
                score = float(input("\nYour score (0-10): "))
                if 0 <= score <= 10:
                    break
                print("Please enter a number between 0 and 10.")
            except ValueError:
                print("Invalid input. Please enter a number.")
            except EOFError:
                # 非対話モードの場合
                print("Non-interactive mode. Using default score of 5.")
                score = 5.0
                break
        
        # 履歴に保存
        self.history['evaluations'].append({
            'iteration': self.history['total_iterations'],
            'timestamp': datetime.now().isoformat(),
            'score': score
        })
        self._save_history()
        
        print(f"\nScore recorded: {score}/10")
        
        return score
    
    def run_cycle(self, auto_label=True, n_samples=10, threshold=7.0):
        """
        完全なサイクルを実行
        
        Args:
            auto_label: 自動ラベリングを実行するか
            n_samples: 評価サンプル数
            threshold: 再学習が不要と判断するスコア閾値
        
        Returns:
            bool: 再学習が必要かどうか
        """
        print("\n" + "="*70)
        print("  UNSUPERVISED LEARNING CYCLE")
        print("="*70)
        
        # ステップ1: 自動ラベリング
        labels_file = self.step1_auto_label(force=auto_label)
        
        # ステップ2: 学習
        checkpoint = self.step2_train(labels_file)
        
        if checkpoint is None:
            print("Training failed!")
            return False
        
        # ステップ3: サンプル評価
        self.step3_evaluate_samples(n_samples)
        
        # ステップ4: ユーザースコア
        score = self.step4_get_user_score()
        
        # 判定
        if score >= threshold:
            print(f"\n✓ Score {score}/10 >= threshold {threshold}")
            print("Model is good enough! Training complete.")
            return False
        else:
            print(f"\n✗ Score {score}/10 < threshold {threshold}")
            print("Model needs improvement. Consider re-training with more epochs.")
            return True
    
    def run_continuous(self, max_iterations=5, threshold=7.0):
        """
        継続的に学習サイクルを実行
        
        Args:
            max_iterations: 最大反復回数
            threshold: 終了スコア閾値
        """
        print("\n" + "="*70)
        print("  CONTINUOUS UNSUPERVISED LEARNING")
        print(f"  Max iterations: {max_iterations}, Threshold: {threshold}")
        print("="*70)
        
        for i in range(max_iterations):
            print(f"\n{'#'*70}")
            print(f"# Iteration {i+1}/{max_iterations}")
            print(f"{'#'*70}")
            
            needs_retrain = self.run_cycle(
                auto_label=(i == 0),  # 最初だけ自動ラベリング
                threshold=threshold
            )
            
            if not needs_retrain:
                print(f"\n=== Training completed after {i+1} iterations! ===")
                break
            
            # エポック数を増やして再学習
            self.epochs = min(self.epochs + 5, 30)
            print(f"\nIncreasing epochs to {self.epochs} for next iteration...")
        
        # 最終レポート
        self._print_final_report()
    
    def _print_final_report(self):
        """最終レポートを表示"""
        print("\n" + "="*70)
        print("  FINAL REPORT")
        print("="*70)
        
        print(f"\nTotal iterations: {self.history['total_iterations']}")
        
        if self.history['evaluations']:
            scores = [e['score'] for e in self.history['evaluations']]
            print(f"Score progression: {' -> '.join(map(str, scores))}")
            print(f"Final score: {scores[-1]}/10")
        
        # ベストモデルのパス
        if self.history['total_iterations'] > 0:
            best_iter = self.history['total_iterations']
            if self.history['evaluations']:
                best_iter = max(
                    self.history['evaluations'],
                    key=lambda x: x['score']
                )['iteration']
            
            best_checkpoint = os.path.join(
                self.checkpoints_dir,
                f"iter{best_iter:03d}",
                'best.pth'
            )
            print(f"\nBest model checkpoint: {best_checkpoint}")


def main():
    parser = argparse.ArgumentParser(description='Unsupervised Learning Pipeline')
    parser.add_argument('--images_dir', type=str, default='images',
                        help='Path to images directory')
    parser.add_argument('--work_dir', type=str, default='unsupervised_work',
                        help='Working directory for outputs')
    parser.add_argument('--mode', type=str, choices=['auto', 'train', 'evaluate', 'full'],
                        default='full', help='Running mode')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs per iteration')
    parser.add_argument('--samples', type=int, default=10,
                        help='Number of samples for evaluation')
    parser.add_argument('--threshold', type=float, default=7.0,
                        help='Score threshold for completion')
    parser.add_argument('--max_iterations', type=int, default=5,
                        help='Maximum training iterations')
    parser.add_argument('--model_type', type=str, choices=['simple', 'resnet'],
                        default='simple', help='Model type')
    
    args = parser.parse_args()
    
    pipeline = UnsupervisedLearningPipeline(
        images_dir=args.images_dir,
        work_dir=args.work_dir
    )
    pipeline.epochs = args.epochs
    pipeline.model_type = args.model_type
    
    if args.mode == 'auto':
        # 自動ラベリングのみ
        pipeline.step1_auto_label(force=True)
    
    elif args.mode == 'train':
        # 学習のみ
        labels_file = os.path.join(pipeline.labels_dir, 'labels_auto.json')
        if not os.path.exists(labels_file):
            labels_file = pipeline.step1_auto_label()
        pipeline.step2_train(labels_file)
    
    elif args.mode == 'evaluate':
        # 評価のみ
        pipeline.step3_evaluate_samples(args.samples)
    
    elif args.mode == 'full':
        # 完全サイクル
        pipeline.run_continuous(
            max_iterations=args.max_iterations,
            threshold=args.threshold
        )


if __name__ == "__main__":
    main()
