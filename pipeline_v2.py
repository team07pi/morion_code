"""
統合パイプライン v2
フロー:
1. 自動ラベリング (label)
2. ラベルデータの評価 (eval-label) - GUI
3. 評価が悪ければラベリングパラメータ調整 → 1に戻る
4. 評価が良ければモデル学習 (train)
5. モデル予測の評価 (eval-model) - GUI
6. 評価が悪ければ再学習 → 4に戻る
7. 完了

使い方:
  python pipeline_v2.py label       # Step 1: ラベリング
  python pipeline_v2.py eval-label  # Step 2: ラベル評価
  python pipeline_v2.py train       # Step 3: モデル学習
  python pipeline_v2.py eval-model  # Step 4: モデル評価
"""

import os
import sys
import json
import glob
import argparse
from datetime import datetime


def check_label_evaluation(work_dir, threshold=7.0):
    """最新のラベル評価結果をチェック"""
    eval_files = glob.glob(os.path.join(work_dir, 'label_eval_*.json'))
    if not eval_files:
        return None, "No label evaluation found"
    
    latest = max(eval_files, key=os.path.getmtime)
    with open(latest, 'r', encoding='utf-8') as f:
        result = json.load(f)
    
    score = result.get('average_score', 0)
    passed = score >= threshold
    
    return passed, f"Label score: {score:.1f}/10 ({'PASS' if passed else 'FAIL'})"


def run_labeling(args):
    """自動ラベリングを実行"""
    print("=" * 50)
    print("Step 1: Auto-Labeling")
    print("=" * 50)
    
    from auto_labeler_v3 import AutoLabelerV3
    labeler = AutoLabelerV3()
    labeler.config['roi_top_ratio'] = args.roi_top
    
    print(f"ROI: Top {args.roi_top*100:.0f}% cut")
    
    output_file = os.path.join(args.work_dir, 'labels.json')
    labeler.process_directory(args.images_dir, output_file)
    
    print(f"\n✓ Labels saved to: {output_file}")
    print("\n>>> Next: python pipeline_v2.py eval-label")


def run_label_evaluation(args):
    """ラベル評価GUIを起動"""
    print("=" * 50)
    print("Step 2: Label Evaluation (GUI)")
    print("=" * 50)
    
    labels_file = os.path.join(args.work_dir, 'labels.json')
    if not os.path.exists(labels_file):
        print(f"✗ Labels file not found: {labels_file}")
        print(">>> First run: python pipeline_v2.py label")
        return False
    
    print(f"Labels: {labels_file}")
    print("Opening evaluation tool...")
    
    import subprocess
    result = subprocess.run([
        sys.executable, 'label_evaluation_tool.py',
        '--images_dir', args.images_dir,
        '--labels', labels_file,
        '--samples', str(args.samples),
        '--work_dir', args.work_dir
    ])
    
    # 結果をチェック
    passed, msg = check_label_evaluation(args.work_dir, args.threshold)
    print(f"\n{msg}")
    
    if passed:
        print("\n>>> Next: python pipeline_v2.py train")
    else:
        print("\n>>> Re-run: python pipeline_v2.py label --roi_top 0.25")
    
    return passed


def run_training(args):
    """モデル学習を実行"""
    print("=" * 50)
    print("Step 3: Model Training")
    print("=" * 50)
    
    labels_file = os.path.join(args.work_dir, 'labels.json')
    if not os.path.exists(labels_file):
        print("✗ Labels not found.")
        print(">>> First run: python pipeline_v2.py label")
        return False
    
    # ラベル評価をチェック
    if not args.force:
        passed, msg = check_label_evaluation(args.work_dir, args.threshold)
        print(f"Label evaluation: {msg}")
        
        if passed is False:
            print("\n✗ Labels did not pass evaluation.")
            print(">>> Improve labels first: python pipeline_v2.py label")
            print(">>> Or force training: python pipeline_v2.py train --force")
            return False
        elif passed is None:
            print("\n⚠ No label evaluation found. Running evaluation first...")
            print(">>> Run: python pipeline_v2.py eval-label")
            return False
    
    print(f"\nTraining with {args.epochs} epochs...")
    
    # train_v2.pyを実行（v3ラベル形式対応）
    import subprocess
    save_dir = args.work_dir
    
    result = subprocess.run([
        sys.executable, 'train_v2.py',
        '--labels_file', labels_file,
        '--epochs', str(args.epochs),
        '--save_dir', save_dir
    ])
    
    model_path = os.path.join(save_dir, 'best_model.pth')
    if result.returncode == 0 and os.path.exists(model_path):
        print(f"\n✓ Model saved to: {model_path}")
        print("\n>>> Next: python pipeline_v2.py eval-model")
        return True
    else:
        print("\n✗ Training failed")
        return False


def run_model_evaluation(args):
    """モデル評価GUIを起動"""
    print("=" * 50)
    print("Step 4: Model Evaluation (GUI)")
    print("=" * 50)
    
    model_path = os.path.join(args.work_dir, 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"✗ Model not found: {model_path}")
        print(">>> First run: python pipeline_v2.py train")
        return False
    
    print(f"Model: {model_path}")
    print("Opening evaluation tool...")
    
    import subprocess
    labels_file = os.path.join(args.work_dir, 'labels.json')
    result = subprocess.run([
        sys.executable, 'model_evaluation_tool.py',
        '--images_dir', args.images_dir,
        '--model', model_path,
        '--labels', labels_file,
        '--samples', str(args.samples),
        '--work_dir', args.work_dir
    ])
    
    return True


def show_status(args):
    """現在のパイプライン状態を表示"""
    print("=" * 50)
    print("Pipeline Status")
    print("=" * 50)
    
    labels_file = os.path.join(args.work_dir, 'labels.json')
    model_path = os.path.join(args.work_dir, 'best_model.pth')
    
    # ラベル状態
    if os.path.exists(labels_file):
        with open(labels_file, 'r') as f:
            labels = json.load(f)
        print(f"[✓] Labels: {len(labels)} images")
    else:
        print("[✗] Labels: Not found")
    
    # ラベル評価状態
    passed, msg = check_label_evaluation(args.work_dir, args.threshold)
    if passed is not None:
        print(f"[{'✓' if passed else '✗'}] Label Eval: {msg}")
    else:
        print("[?] Label Eval: Not evaluated")
    
    # モデル状態
    if os.path.exists(model_path):
        print(f"[✓] Model: {model_path}")
    else:
        print("[✗] Model: Not trained")
    
    # 次のステップを提案
    print("\n--- Next Step ---")
    if not os.path.exists(labels_file):
        print(">>> python pipeline_v2.py label")
    elif passed is None:
        print(">>> python pipeline_v2.py eval-label")
    elif not passed:
        print(">>> python pipeline_v2.py label --roi_top 0.25  # Adjust and re-label")
    elif not os.path.exists(model_path):
        print(">>> python pipeline_v2.py train")
    else:
        print(">>> python pipeline_v2.py eval-model")


def main():
    parser = argparse.ArgumentParser(
        description='Integrated ML Pipeline v2',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Workflow:
  1. label      - Auto-generate labels from images
  2. eval-label - Evaluate label quality (GUI)
  3. train      - Train model (requires passed labels)
  4. eval-model - Evaluate model predictions (GUI)
  
Example:
  python pipeline_v2.py label
  python pipeline_v2.py eval-label --samples 20
  python pipeline_v2.py train --epochs 20
  python pipeline_v2.py eval-model
        """
    )
    
    parser.add_argument('--images_dir', type=str, default='images',
                        help='Directory containing images')
    parser.add_argument('--work_dir', type=str, default='pipeline_work',
                        help='Working directory for outputs')
    parser.add_argument('--samples', type=int, default=10,
                        help='Number of samples for evaluation')
    parser.add_argument('--threshold', type=float, default=7.0,
                        help='Minimum score to pass evaluation (0-10)')
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # status コマンド
    status_parser = subparsers.add_parser('status', help='Show pipeline status')
    
    # label コマンド
    label_parser = subparsers.add_parser('label', help='Run auto-labeling')
    label_parser.add_argument('--roi_top', type=float, default=0.30,
                              help='ROI: top portion to ignore (0.0-1.0)')
    
    # eval-label コマンド
    eval_label_parser = subparsers.add_parser('eval-label', 
                                               help='Evaluate labels (GUI)')
    
    # train コマンド
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--epochs', type=int, default=10,
                              help='Number of training epochs')
    train_parser.add_argument('--force', action='store_true',
                              help='Train even if labels not evaluated')
    
    # eval-model コマンド
    eval_model_parser = subparsers.add_parser('eval-model', 
                                               help='Evaluate model (GUI)')
    
    args = parser.parse_args()
    
    os.makedirs(args.work_dir, exist_ok=True)
    
    if args.command == 'status':
        show_status(args)
    elif args.command == 'label':
        run_labeling(args)
    elif args.command == 'eval-label':
        run_label_evaluation(args)
    elif args.command == 'train':
        run_training(args)
    elif args.command == 'eval-model':
        run_model_evaluation(args)
    else:
        parser.print_help()
        print("\n")
        show_status(args)


if __name__ == "__main__":
    main()
