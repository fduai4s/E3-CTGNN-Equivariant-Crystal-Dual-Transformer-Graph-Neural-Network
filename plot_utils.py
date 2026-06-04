"""
Plotting utilities for training curves.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend.
import matplotlib.pyplot as plt


def plot_training_curves(metrics_csv, outdir, task='regression'):
    """
    Plot training curves.
    
    Args:
        metrics_csv: path to metrics.csv
        outdir: output directory
        task: 'regression' or 'classification'
    """
    try:
        # Load metrics data
        df = pd.read_csv(metrics_csv)
        
        # Split training and validation metrics
        train_df = df[df['split'] == 'train']
        val_df = df[df['split'] == 'val']
        
        # Current epoch
        current_epoch = int(df['epoch'].max())
        
        if task == 'regression':
            # Create subplots for loss, MAE, and R2
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            # Add a title with the current epoch
            fig.suptitle(f'Training Progress (Epoch {current_epoch})', fontsize=16, fontweight='bold', y=1.02)
            
            # Loss curve
            ax = axes[0]
            ax.plot(train_df['epoch'], train_df['loss'], 'b-', label='Train Loss', linewidth=2)
            ax.plot(val_df['epoch'], val_df['loss'], 'r-', label='Val Loss', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Loss', fontsize=12)
            ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # MAE curve
            ax = axes[1]
            ax.plot(train_df['epoch'], train_df['mae'], 'b-', label='Train MAE', linewidth=2)
            ax.plot(val_df['epoch'], val_df['mae'], 'r-', label='Val MAE', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('MAE', fontsize=12)
            ax.set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Mark the best point
            best_val_idx = val_df['mae'].idxmin()
            best_epoch = val_df.loc[best_val_idx, 'epoch']
            best_mae = val_df.loc[best_val_idx, 'mae']
            ax.plot(best_epoch, best_mae, 'r*', markersize=15, label=f'Best: {best_mae:.4f}')
            ax.legend(fontsize=10)
            
            # R2 curve
            ax = axes[2]
            ax.plot(train_df['epoch'], train_df['r2'], 'b-', label='Train R²', linewidth=2)
            ax.plot(val_df['epoch'], val_df['r2'], 'r-', label='Val R²', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('R² Score', fontsize=12)
            ax.set_title('R² Score', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Mark the best point
            best_val_idx = val_df['r2'].idxmax()
            best_epoch = val_df.loc[best_val_idx, 'epoch']
            best_r2 = val_df.loc[best_val_idx, 'r2']
            ax.plot(best_epoch, best_r2, 'r*', markersize=15, label=f'Best: {best_r2:.4f}')
            ax.legend(fontsize=10)
            
        else:  # classification
            # Create subplots for loss and AUC
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Add a title with the current epoch
            fig.suptitle(f'Training Progress (Epoch {current_epoch})', fontsize=16, fontweight='bold', y=1.02)
            
            # Loss curve
            ax = axes[0]
            ax.plot(train_df['epoch'], train_df['loss'], 'b-', label='Train Loss', linewidth=2)
            ax.plot(val_df['epoch'], val_df['loss'], 'r-', label='Val Loss', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Loss', fontsize=12)
            ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # AUC curve
            ax = axes[1]
            ax.plot(train_df['epoch'], train_df['auc'], 'b-', label='Train AUC', linewidth=2)
            ax.plot(val_df['epoch'], val_df['auc'], 'r-', label='Val AUC', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('AUC', fontsize=12)
            ax.set_title('AUC Score', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Mark the best point
            best_val_idx = val_df['auc'].idxmax()
            best_epoch = val_df.loc[best_val_idx, 'epoch']
            best_auc = val_df.loc[best_val_idx, 'auc']
            ax.plot(best_epoch, best_auc, 'r*', markersize=15, label=f'Best: {best_auc:.4f}')
            ax.legend(fontsize=10)
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(outdir, 'training_curves.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Training curves saved to: {output_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"Warning: Failed to generate training curves: {e}")
