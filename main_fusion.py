"""
Training script for the E3NN + CTGNN fusion model.
"""

import argparse
import os
import sys
import time
import warnings
from random import sample

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from torch.optim.lr_scheduler import MultiStepLR
import random
from sklearn.metrics import r2_score
import pandas as pd
import csv
import shutil

# Import fusion modules
try:
    from .fusion_data import FusionCIFData, get_train_val_test_loader
    from .fusion_data import collate_pool_fusion, collate_pool_fusion_train
    from .fusion_model import E3NN_CTGNN_Fusion
    from .plot_utils import plot_training_curves
except ImportError:
    from fusion_data import FusionCIFData, get_train_val_test_loader
    from fusion_data import collate_pool_fusion, collate_pool_fusion_train
    from fusion_model import E3NN_CTGNN_Fusion
    from plot_utils import plot_training_curves

warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")


# Helper classes

class Normalizer(object):
    """Normalize target values."""
    def __init__(self, tensor):
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


class AverageMeter(object):
    """Track current and average values."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def mae(prediction, target):
    """Compute mean absolute error."""
    return torch.mean(torch.abs(target - prediction))


# Argument parsing
parser = argparse.ArgumentParser(description='E3NN + CTGNN Fusion Model')

# Data parameters
parser.add_argument('--data-path', default='data/pero', type=str,
                    help='dataset path')
parser.add_argument('--task', choices=['regression', 'classification'],
                    default='regression', help='task type')
parser.add_argument('--max-num-nbr', default=12, type=int,
                    help='maximum number of neighbors')
parser.add_argument('--radius', default=8.0, type=float,
                    help='cutoff radius for neighbors')

# Training parameters
parser.add_argument('--epochs', default=300, type=int,
                    help='number of epochs')
parser.add_argument('--batch-size', default=48, type=int,
                    help='batch size')
parser.add_argument('--lr', default=0.006, type=float,
                    help='learning rate')
parser.add_argument('--weight-decay', default=0.001, type=float,
                    help='weight decay')
parser.add_argument('--momentum', default=0.9, type=float,
                    help='momentum for SGD')
parser.add_argument('--optim', default='SGD', choices=['SGD', 'Adam'],
                    help='optimizer')
parser.add_argument('--lr-milestones', default=[100, 200], nargs='+', type=int,
                    help='learning rate milestones')

# E3NN parameters
parser.add_argument('--e3nn-atom-fea-len', default=64, type=int,
                    help='E3NN atom feature length')
parser.add_argument('--e3nn-n-conv', default=3, type=int,
                    help='E3NN number of conv layers')
parser.add_argument('--e3nn-h-fea-len', default=128, type=int,
                    help='E3NN hidden feature length')
parser.add_argument('--e3nn-n-h', default=1, type=int,
                    help='E3NN number of hidden layers')
parser.add_argument('--e3nn-lmax', default=2, type=int,
                    help='E3NN maximum l for spherical harmonics')
parser.add_argument('--e3nn-num-radial', default=32, type=int,
                    help='E3NN number of radial basis functions')

# CTGNN parameters
parser.add_argument('--ctgnn-atom-fea-len', default=128, type=int,
                    help='CTGNN atom feature length')
parser.add_argument('--ctgnn-n-conv', default=5, type=int,
                    help='CTGNN number of conv layers')
parser.add_argument('--ctgnn-h-fea-len', default=128, type=int,
                    help='CTGNN hidden feature length')
parser.add_argument('--ctgnn-n-h', default=3, type=int,
                    help='CTGNN number of hidden layers')

# Fusion MLP parameters
parser.add_argument('--fusion-hidden-dims', default=[256, 128], nargs='+', type=int,
                    help='fusion MLP hidden dimensions')
parser.add_argument('--fusion-dropout', default=0.1, type=float,
                    help='fusion MLP dropout')

# Data loading parameters
parser.add_argument('--workers', default=0, type=int,
                    help='number of data loading workers')
parser.add_argument('--persistent-workers', action='store_true',
                    help='use persistent workers for data loading')
parser.add_argument('--prefetch-factor', default=None, type=int,
                    help='prefetch factor for data loading')
parser.add_argument('--train-ratio', default=0.8, type=float,
                    help='training data ratio')
parser.add_argument('--val-ratio', default=0.1, type=float,
                    help='validation data ratio')
parser.add_argument('--test-ratio', default=0.1, type=float,
                    help='test data ratio')
parser.add_argument('--train-size', default=None, type=int,
                    help='training data size')
parser.add_argument('--val-size', default=None, type=int,
                    help='validation data size')
parser.add_argument('--test-size', default=None, type=int,
                    help='test data size')

# Other parameters
parser.add_argument('--cuda', action='store_true', default=True,
                    help='use CUDA')
parser.add_argument('--device', default='cuda:0', type=str,
                    help='CUDA device')
parser.add_argument('--outdir', default='results_fusion', type=str,
                    help='output directory')
parser.add_argument('--cache', action='store_true', default=True,
                    help='use cache')
parser.add_argument('--cache-dir', default=None, type=str,
                    help='cache directory')
parser.add_argument('--print-freq', default=50, type=int,
                    help='print frequency')
parser.add_argument('--resume', default='', type=str,
                    help='path to checkpoint')
parser.add_argument('--tqdm', action='store_true', default=True,
                    help='use tqdm progress bars')
parser.add_argument('--warmup-cache', action='store_true', default=True,
                    help='automatically warmup cache before training')
parser.add_argument('--no-warmup-cache', dest='warmup_cache', action='store_false',
                    help='disable automatic cache warmup')

args = parser.parse_args()

# Set random seeds
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Set device
if args.cuda and torch.cuda.is_available():
    device = torch.device(args.device)
else:
    device = torch.device('cpu')

print("=" * 80)
print("E3NN + CTGNN Fusion Model Training")
print("=" * 80)
print(f"Device: {device}")
print(f"Task: {args.task}")
print(f"Data path: {args.data_path}")
print(f"Batch size: {args.batch_size}")
print(f"Epochs: {args.epochs}")
print(f"Output dir: {args.outdir}")
print("=" * 80)

# Create output directory
os.makedirs(args.outdir, exist_ok=True)

# Load dataset
print("\n[1/7] Loading dataset...")
dataset = FusionCIFData(
    root_dir=args.data_path,
    max_num_nbr=args.max_num_nbr,
    radius=args.radius,
    cache=args.cache,
    cache_dir=args.cache_dir
)
print(f"✓ Dataset loaded: {len(dataset)} samples")

# Create data loaders
print("\n[2/7] Creating data loaders...")
print(f"  Configuration:")
print(f"    - Batch size: {args.batch_size}")
print(f"    - Workers: {args.workers}")
print(f"    - Cache: {args.cache}")
print(f"    - Persistent workers: {args.persistent_workers}")
print(f"    - Prefetch factor: {args.prefetch_factor}")

train_loader, val_loader, test_loader = get_train_val_test_loader(
    dataset=dataset,
    collate_fn=collate_pool_fusion,
    collate_fn_train=collate_pool_fusion_train,
    batch_size=args.batch_size,
    train_ratio=args.train_ratio,
    val_ratio=args.val_ratio,
    test_ratio=args.test_ratio,
    num_workers=args.workers,
    pin_memory=args.cuda,
    persistent_workers=args.persistent_workers,
    prefetch_factor=args.prefetch_factor,
    train_size=args.train_size,
    val_size=args.val_size,
    test_size=args.test_size,
    return_test=True
)
print(f"✓ Data loaders created")
print(f"  - Train batches: {len(train_loader)}")
print(f"  - Val batches: {len(val_loader)}")
print(f"  - Test batches: {len(test_loader)}")

# Initialize normalizer
print("\n[3/7] Initializing normalizer...")
if args.task == 'classification':
    normalizer = Normalizer(torch.zeros(2))
    normalizer.load_state_dict({'mean': 0., 'std': 1.})
else:
    if len(dataset) < 500:
        print(f"  Sampling all {len(dataset)} data points...")
        sample_indices = list(range(len(dataset)))
    else:
        print(f"  Sampling 500 data points from {len(dataset)} total...")
        sample_indices = sample(range(len(dataset)), 500)
    
    print(f"  Loading samples...")
    try:
        from tqdm import tqdm
        sample_data_list = [dataset[i] for i in tqdm(sample_indices, desc="  Loading samples", leave=False)]
    except ImportError:
        sample_data_list = [dataset[i] for i in sample_indices]
    
    print(f"  Collating samples...")
    _, _, sample_target, _ = collate_pool_fusion(sample_data_list)
    print(f"  Creating normalizer...")
    normalizer = Normalizer(sample_target)
print(f"✓ Normalizer initialized (mean={normalizer.mean:.4f}, std={normalizer.std:.4f})")

# Cache warmup
if args.cache and args.warmup_cache:
    cache_dir = args.cache_dir or os.path.join(args.data_path, 'cache_fusion')
    
    if os.path.exists(cache_dir):
        cached_files = len([f for f in os.listdir(cache_dir) if f.endswith('.pt')])
        cache_ratio = cached_files / len(dataset)
        
        print(f"\n[Cache Check] {cached_files}/{len(dataset)} samples cached ({cache_ratio*100:.1f}%)")
        
        if cache_ratio < 0.95:
            missing = len(dataset) - cached_files
            print(f"⚠️  {missing} samples not cached yet")
            print(f"   Warming up cache (speeds up training 100x!)")
            
            try:
                from tqdm import tqdm
                for i in tqdm(range(len(dataset)), desc="   Warming cache", leave=False):
                    _ = dataset[i]
            except ImportError:
                for i in range(len(dataset)):
                    if i % 500 == 0:
                        print(f"   Progress: {i}/{len(dataset)}")
                    _ = dataset[i]
            
            cached_files = len([f for f in os.listdir(cache_dir) if f.endswith('.pt')])
            print(f"   ✓ Cache complete: {cached_files}/{len(dataset)} samples")
        else:
            print(f"✓ Cache is complete, training will be fast!")
    else:
        print(f"\n[Cache Check] No cache found, building cache...")
        os.makedirs(cache_dir, exist_ok=True)
        
        try:
            from tqdm import tqdm
            for i in tqdm(range(len(dataset)), desc="   Building cache", leave=False):
                _ = dataset[i]
        except ImportError:
            for i in range(len(dataset)):
                if i % 500 == 0:
                    print(f"   Progress: {i}/{len(dataset)}")
                _ = dataset[i]
        
        cached_files = len([f for f in os.listdir(cache_dir) if f.endswith('.pt')])
        print(f"   ✓ Cache built: {cached_files}/{len(dataset)} samples")

# Build model
print("\n[4/7] Building model...")
# Get feature dimensions
structures, _, _ = dataset[0]
orig_atom_fea_len = structures[0].shape[-1]  # atom_fea_ctgnn
nbr_fea_len = structures[1].shape[-1]  # nbr_fea

model = E3NN_CTGNN_Fusion(
    orig_atom_fea_len=orig_atom_fea_len,
    nbr_fea_len=nbr_fea_len,
    # E3NN parameters
    e3nn_atom_fea_len=args.e3nn_atom_fea_len,
    e3nn_n_conv=args.e3nn_n_conv,
    e3nn_h_fea_len=args.e3nn_h_fea_len,
    e3nn_n_h=args.e3nn_n_h,
    e3nn_lmax=args.e3nn_lmax,
    e3nn_num_radial=args.e3nn_num_radial,
    e3nn_cutoff=args.radius,
    # CTGNN parameters
    ctgnn_atom_fea_len=args.ctgnn_atom_fea_len,
    ctgnn_n_conv=args.ctgnn_n_conv,
    ctgnn_h_fea_len=args.ctgnn_h_fea_len,
    ctgnn_n_h=args.ctgnn_n_h,
    # Fusion MLP parameters
    fusion_hidden_dims=args.fusion_hidden_dims,
    fusion_dropout=args.fusion_dropout,
    # Task type
    classification=(args.task == 'classification')
)

model = model.to(device)
print(f"✓ Model built")
print(f"  - E3NN output dim: {model.e3nn_encoder.output_dim}")
print(f"  - CTGNN output dim: {model.ctgnn_encoder.output_dim}")
print(f"  - Fusion input dim: {model.e3nn_encoder.output_dim + model.ctgnn_encoder.output_dim}")

# Loss function and optimizer
print("\n[5/7] Setting up optimizer and criterion...")
if args.task == 'classification':
    criterion = nn.NLLLoss()
else:
    criterion = nn.MSELoss()

if args.optim == 'SGD':
    optimizer = optim.SGD(model.parameters(), args.lr,
                          momentum=args.momentum,
                          weight_decay=args.weight_decay)
elif args.optim == 'Adam':
    optimizer = optim.Adam(model.parameters(), args.lr,
                           weight_decay=args.weight_decay)

scheduler = MultiStepLR(optimizer, milestones=args.lr_milestones, gamma=0.1)
print(f"✓ Optimizer: {args.optim}, LR: {args.lr}")

# Load checkpoint
print("\n[6/7] Loading checkpoint (if any)...")
if args.resume:
    if os.path.isfile(args.resume):
        print(f"=> loading checkpoint '{args.resume}'")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        args.start_epoch = checkpoint['epoch']
        print(f"=> loaded checkpoint (epoch {checkpoint['epoch']})")
    else:
        print(f"=> no checkpoint found at '{args.resume}'")
else:
    print("✓ No checkpoint to load")

# Start training
print("\n[7/7] Starting training...")
print("=" * 80)


# Train and validation functions

def train(train_loader, model, criterion, optimizer, epoch, normalizer):
    """Training loop for one epoch."""
    batch_time = AverageMeter()
    losses = AverageMeter()
    mae_errors = AverageMeter()
    r2_scores = AverageMeter()
    
    model.train()
    
    end = time.time()
    
    # Add tqdm progress bar
    pbar = None
    data_iter = enumerate(train_loader)
    if args.tqdm:
        try:
            from tqdm import tqdm
            pbar = tqdm(train_loader, desc=f"Train E{epoch+1}", leave=False)
            data_iter = enumerate(pbar)
        except Exception:
            pass
    
    for i, (ctgnn_input, e3nn_input, target, _) in data_iter:
        # Move tensors to the selected device
        ctgnn_input = tuple(x.to(device) if isinstance(x, torch.Tensor) else 
                           [idx.to(device) for idx in x] for x in ctgnn_input)
        e3nn_input = tuple(x.to(device) if isinstance(x, torch.Tensor) else 
                          [idx.to(device) for idx in x] for x in e3nn_input)
        target = target.to(device)
        
        # Normalize targets
        if args.task == 'regression':
            target_normed = normalizer.norm(target)
        else:
            target_normed = target.view(-1).long()
        
        # Forward pass
        output = model(ctgnn_input, e3nn_input)
        loss = criterion(output, target_normed)
        
        # Compute MAE and R2
        if args.task == 'regression':
            mae_error = mae(normalizer.denorm(output.data.cpu()), target.cpu())
            losses.update(loss.data.cpu().item(), target.size(0))
            mae_errors.update(mae_error.item(), target.size(0))
            
            # Compute R2
            try:
                r2 = r2_score(target.cpu().numpy(), normalizer.denorm(output.data.cpu()).numpy())
                r2_scores.update(r2, target.size(0))
            except:
                r2_scores.update(0, target.size(0))
        
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update timing
        batch_time.update(time.time() - end)
        end = time.time()
        
        # Update progress bar
        if pbar is not None:
            pbar.set_postfix(loss=float(losses.avg), mae=float(mae_errors.avg), r2=float(r2_scores.avg))
        
        # Print progress
        if i % args.print_freq == 0:
            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})\t'
                  f'R2 {r2_scores.val:.3f} ({r2_scores.avg:.3f})')
    
    return {
        'loss': float(losses.avg),
        'mae': float(mae_errors.avg),
        'r2': float(r2_scores.avg)
    }

# Validation function
def validate(val_loader, model, criterion, normalizer, test=False):
    """Validation or test loop."""
    losses = AverageMeter()
    mae_errors = AverageMeter()
    r2_scores = AverageMeter()
    
    if test:
        test_targets = []
        test_preds = []
        test_cif_ids = []
    
    model.eval()
    
    # Add tqdm progress bar
    pbar = None
    data_iter = enumerate(val_loader)
    if args.tqdm:
        try:
            from tqdm import tqdm
            desc = "Test" if test else "Val"
            pbar = tqdm(val_loader, desc=desc, leave=False)
            data_iter = enumerate(pbar)
        except Exception:
            pass
    
    with torch.no_grad():
        for i, (ctgnn_input, e3nn_input, target, batch_cif_ids) in data_iter:
            # Move tensors to the selected device
            ctgnn_input = tuple(x.to(device) if isinstance(x, torch.Tensor) else 
                               [idx.to(device) for idx in x] for x in ctgnn_input)
            e3nn_input = tuple(x.to(device) if isinstance(x, torch.Tensor) else 
                              [idx.to(device) for idx in x] for x in e3nn_input)
            target = target.to(device)
            
            # Normalize targets
            if args.task == 'regression':
                target_normed = normalizer.norm(target)
            else:
                target_normed = target.view(-1).long()
            
            # Forward pass
            output = model(ctgnn_input, e3nn_input)
            loss = criterion(output, target_normed)
            
            # Compute MAE and R2
            if args.task == 'regression':
                mae_error = mae(normalizer.denorm(output.data.cpu()), target.cpu())
                losses.update(loss.data.cpu().item(), target.size(0))
                mae_errors.update(mae_error.item(), target.size(0))
                
                # Compute R2
                try:
                    r2 = r2_score(target.cpu().numpy(), normalizer.denorm(output.data.cpu()).numpy())
                    r2_scores.update(r2, target.size(0))
                except:
                    r2_scores.update(0, target.size(0))
                
                # Store test results
                if test:
                    test_pred = normalizer.denorm(output.data.cpu())
                    test_target = target.cpu()
                    test_preds += test_pred.view(-1).tolist()
                    test_targets += test_target.view(-1).tolist()
                    test_cif_ids += batch_cif_ids
            
            # Update progress bar
            if pbar is not None:
                pbar.set_postfix(loss=float(losses.avg), mae=float(mae_errors.avg), r2=float(r2_scores.avg))
    
    if test:
        star_label = '**'
        # Save test results to CSV
        with open(os.path.join(args.outdir, 'test_results.csv'), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['cif_id', 'target', 'prediction'])
            for cif_id, target, pred in zip(test_cif_ids, test_targets, test_preds):
                writer.writerow([cif_id, target, pred])
    else:
        star_label = '*'
    
    print(f' {star_label} MAE {mae_errors.avg:.3f}\tR2 {r2_scores.avg:.3f}')
    
    if test:
        return mae_errors.avg, r2_scores.avg, losses.avg, test_targets, test_preds, test_cif_ids
    else:
        return mae_errors.avg, r2_scores.avg, losses.avg


# Save checkpoint
def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, os.path.join(args.outdir, filename))
    if is_best:
        shutil.copyfile(os.path.join(args.outdir, filename), 
                       os.path.join(args.outdir, 'model_best.pth.tar'))


# Training loop

print("\n" + "=" * 80)
print("Starting training...")
print("=" * 80)

# Initialize CSV files
metrics_csv = os.path.join(args.outdir, 'metrics.csv')
summary_csv = os.path.join(args.outdir, 'final_metrics.csv')

if not os.path.exists(metrics_csv):
    with open(metrics_csv, 'w') as f:
        f.write('epoch,split,loss,mae,r2\n')

# Add epoch-level tqdm progress bar
try:
    from tqdm import tqdm
    epoch_pbar = tqdm(range(args.epochs), desc="Training", position=0)
    use_epoch_tqdm = True
except ImportError:
    epoch_pbar = range(args.epochs)
    use_epoch_tqdm = False

best_mae_error = 1e10
best_r2_score = 0.0
best_mae_error_r2 = 0.0
best_r2_score_mae = 1e10

for epoch in epoch_pbar:
    # Train
    train_metrics = train(train_loader, model, criterion, optimizer, epoch, normalizer)
    
    # Validate
    mae_error, r2_score_val, val_loss = validate(val_loader, model, criterion, normalizer)
    
    # Update learning rate
    scheduler.step()
    
    # Update epoch progress bar
    if use_epoch_tqdm:
        epoch_pbar.set_postfix({
            'train_loss': f"{train_metrics['loss']:.4f}",
            'train_mae': f"{train_metrics['mae']:.4f}",
            'val_mae': f"{mae_error:.4f}",
            'val_r2': f"{r2_score_val:.4f}"
        })
    
    # Save best model
    is_best = mae_error < best_mae_error
    if is_best:
        best_mae_error = mae_error
        best_mae_error_r2 = r2_score_val
    
    is_best_r2 = r2_score_val > best_r2_score
    if is_best_r2:
        best_r2_score = r2_score_val
        best_r2_score_mae = mae_error
    
    save_checkpoint({
        'epoch': epoch + 1,
        'state_dict': model.state_dict(),
        'best_mae_error': best_mae_error,
        'best_r2_score': best_r2_score,
        'optimizer': optimizer.state_dict(),
        'normalizer': normalizer.state_dict(),
        'args': vars(args)
    }, is_best)
    
    # Save metrics to CSV
    with open(metrics_csv, 'a') as f:
        f.write(f"{epoch + 1},train,{train_metrics['loss']:.6f},{train_metrics['mae']:.6f},{train_metrics['r2']:.6f}\n")
        f.write(f"{epoch + 1},val,{val_loss:.6f},{mae_error:.6f},{r2_score_val:.6f}\n")
    
    # Update training curves every 20 epochs
    if (epoch + 1) % 20 == 0:
        print(f"\n[Updating training curves at epoch {epoch + 1}...]")
        plot_training_curves(metrics_csv, args.outdir, args.task)
    
    print(f'Epoch {epoch + 1}: Best MAE = {best_mae_error:.4f}, Best R2 = {best_r2_score:.4f}\n')

# Print best validation results
print("\n" + "=" * 80)
print("Best Validation Results:")
print("=" * 80)
print(f"Best MAE: {best_mae_error:.4f} (R2: {best_mae_error_r2:.4f})")
print(f"Best R2: {best_r2_score:.4f} (MAE: {best_r2_score_mae:.4f})")

# Test
print("\n" + "=" * 80)
print("Testing on test set...")
print("=" * 80)

best_checkpoint = torch.load(os.path.join(args.outdir, 'model_best.pth.tar'))
model.load_state_dict(best_checkpoint['state_dict'])
test_mae, test_r2, test_loss, test_targets, test_preds, test_cif_ids = validate(
    test_loader, model, criterion, normalizer, test=True
)

print(f"\nFinal Results:")
print(f"  Best Val MAE: {best_mae_error:.4f} (R2: {best_mae_error_r2:.4f})")
print(f"  Best Val R2: {best_r2_score:.4f} (MAE: {best_r2_score_mae:.4f})")
print(f"  Test MAE: {test_mae:.4f}")
print(f"  Test R2: {test_r2:.4f}")
print(f"  Test Loss: {test_loss:.4f}")

# Save final summary
with open(summary_csv, 'w') as f:
    f.write('best_mae,best_mae_r2,best_r2,best_r2_mae,test_mae,test_r2\n')
    f.write(f"{best_mae_error:.6f},{best_mae_error_r2:.6f},{best_r2_score:.6f},{best_r2_score_mae:.6f},{test_mae:.6f},{test_r2:.6f}\n")

# Save detailed results
with open(os.path.join(args.outdir, 'results.txt'), 'w') as f:
    f.write("=" * 50 + "\n")
    f.write("E3NN + CTGNN Fusion Model - Final Results\n")
    f.write("=" * 50 + "\n\n")
    f.write("Validation Results:\n")
    f.write(f"  Best MAE: {best_mae_error:.4f} (R2: {best_mae_error_r2:.4f})\n")
    f.write(f"  Best R2: {best_r2_score:.4f} (MAE: {best_r2_score_mae:.4f})\n\n")
    f.write("Test Results:\n")
    f.write(f"  Test MAE: {test_mae:.4f}\n")
    f.write(f"  Test R2: {test_r2:.4f}\n")
    f.write(f"  Test Loss: {test_loss:.4f}\n")

# Generate final training curves
print("\n[Generating final training curves...]")
plot_training_curves(metrics_csv, args.outdir, args.task)

print("\n" + "=" * 80)
print("Training completed!")
print("=" * 80)
print(f"\nResults saved to: {args.outdir}")
print(f"  - metrics.csv: Training metrics for each epoch")
print(f"  - final_metrics.csv: Summary of best results")
print(f"  - test_results.csv: Predictions for test set")
print(f"  - training_curves.png: Training curves visualization")
print(f"  - model_best.pth.tar: Best model checkpoint")
print(f"  - checkpoint.pth.tar: Latest checkpoint")

