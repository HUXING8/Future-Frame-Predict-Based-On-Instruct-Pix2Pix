"""
Training script for Future Frame Prediction Model
Supports multi-task training with mixed precision and distributed training.
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from accelerate import Accelerator
from tqdm import tqdm
import json
from pathlib import Path
import time

from dataset import SomethingSomethingDataset, collate_fn
from model import FutureFramePredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Train Future Frame Prediction Model")
    
    # Data
    parser.add_argument("--data_dir", type=str, default="data/frame_select",
                        help="Path to frame_select data directory")
    parser.add_argument("--video_dir", type=str, default="dataset/20bn-something-something-v2",
                        help="Path to video directory")
    parser.add_argument("--tasks", type=str, nargs="+", 
                        default=["move_object", "drop_object", "cover_object"],
                        help="Task types to train on")
    
    # Model
    parser.add_argument("--pretrained_model_path", type=str, default="models/instruct-pix2pix",
                        help="Path to pretrained InstructPix2Pix model")
    parser.add_argument("--num_history_frames", type=int, default=20,
                        help="Number of history frames")
    parser.add_argument("--resolution", type=int, default=256,
                        help="Image resolution")
    
    # Training
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size per device")
    parser.add_argument("--num_epochs", type=int, default=20,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_steps", type=int, default=500,
                        help="Number of warmup steps")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--mixed_precision", type=str, default="fp16", 
                        choices=["no", "fp16", "bf16"],
                        help="Mixed precision training")
    
    # Logging and checkpointing
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--logging_steps", type=int, default=50,
                        help="Log every N steps")
    parser.add_argument("--save_epochs", type=int, default=1,
                        help="Save checkpoint every N epochs (always saves best and last)")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    # Data loading
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Number of data loading workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_loss_curve(train_losses: list, val_losses: list, save_path: str):
    """Plot training and validation loss curves."""
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    if val_losses:
        plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {save_path}")


def save_checkpoint(model, optimizer, lr_scheduler, epoch, step, save_path, is_best=False):
    """Save training checkpoint."""
    os.makedirs(save_path, exist_ok=True)
    
    # Save model
    model.save_pretrained(save_path)
    
    # Save optimizer and scheduler
    checkpoint_type = "best" if is_best else "last"
    torch.save({
        'epoch': epoch,
        'step': step,
        'optimizer_state_dict': optimizer.state_dict(),
        'lr_scheduler_state_dict': lr_scheduler.state_dict(),
    }, os.path.join(save_path, 'training_state.pt'))
    
    print(f"Checkpoint ({checkpoint_type}) saved to {save_path}")


def load_checkpoint(model, optimizer, lr_scheduler, checkpoint_path):
    """Load training checkpoint."""
    # Load model
    model.load_pretrained(checkpoint_path)
    
    # Load optimizer and scheduler
    training_state = torch.load(os.path.join(checkpoint_path, 'training_state.pt'))
    optimizer.load_state_dict(training_state['optimizer_state_dict'])
    lr_scheduler.load_state_dict(training_state['lr_scheduler_state_dict'])
    
    return training_state['epoch'], training_state['step']


def train(args):
    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save training config
    if accelerator.is_main_process:
        with open(output_dir / "config.json", "w") as f:
            json.dump(vars(args), f, indent=2)
    
    # Create datasets
    if accelerator.is_main_process:
        print(f"Loading datasets for tasks: {args.tasks}")
    
    train_dataset = SomethingSomethingDataset(
        data_dir=args.data_dir,
        video_dir=args.video_dir,
        split='train',
        tasks=args.tasks,
        num_history_frames=args.num_history_frames,
        resolution=args.resolution,
    )
    
    val_dataset = SomethingSomethingDataset(
        data_dir=args.data_dir,
        video_dir=args.video_dir,
        split='validation',
        tasks=args.tasks,
        num_history_frames=args.num_history_frames,
        resolution=args.resolution,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # Create model
    if accelerator.is_main_process:
        print("Loading model...")
    
    model = FutureFramePredictor(
        pretrained_model_path=args.pretrained_model_path,
        num_history_frames=args.num_history_frames,
        device=accelerator.device,
    )
    
    # Create optimizer
    # Only optimize UNet (no temporal aggregator in direct concatenation method)
    optimizer = AdamW(
        model.unet.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    
    # Create learning rate scheduler
    total_steps = len(train_loader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=args.warmup_steps,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - args.warmup_steps,
        eta_min=1e-7,
    )
    lr_scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_steps],
    )
    
    # Prepare for distributed training
    model, optimizer, train_loader, val_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, lr_scheduler
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    global_step = 0
    best_val_loss = float('inf')
    train_losses_per_epoch = []
    val_losses_per_epoch = []
    
    if args.resume_from_checkpoint is not None:
        if accelerator.is_main_process:
            print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        start_epoch, global_step = load_checkpoint(
            model, optimizer, lr_scheduler, args.resume_from_checkpoint
        )
    
    # Training loop
    if accelerator.is_main_process:
        print(f"\n{'='*50}")
        print(f"Starting training")
        print(f"Total epochs: {args.num_epochs}")
        print(f"Train samples: {len(train_dataset)}")
        print(f"Val samples: {len(val_dataset)}")
        print(f"Batch size per device: {args.batch_size}")
        print(f"Total steps: {total_steps}")
        print(f"{'='*50}\n")
    
    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        train_loss = 0.0
        epoch_train_loss = 0.0
        
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{args.num_epochs}",
            disable=not accelerator.is_main_process,
        )
        
        for step, batch in enumerate(progress_bar):
            # Skip None batches (all samples failed to load)
            if batch is None:
                continue
                
            with accelerator.accumulate(model):
                # Forward pass
                history_frames = batch['history_frames']  # [B, T, C, H, W]
                target_frames = batch['target_frames']    # [B, C, H, W]
                instructions = batch['instructions']      # List[str]
                
                output = model(history_frames, target_frames, instructions)
                loss = output['loss']
                
                # Backward pass
                accelerator.backward(loss)
                
                # Clip gradients
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            # Logging
            train_loss += loss.detach().item()
            epoch_train_loss += loss.detach().item()
            
            if accelerator.sync_gradients:
                global_step += 1
                
                if global_step % args.logging_steps == 0:
                    avg_loss = train_loss / args.logging_steps
                    current_lr = optimizer.param_groups[0]['lr']
                    
                    if accelerator.is_main_process:
                        progress_bar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'lr': f'{current_lr:.2e}',
                        })
                    
                    train_loss = 0.0
        
        # Calculate epoch average training loss
        epoch_train_loss = epoch_train_loss / len(train_loader)
        train_losses_per_epoch.append(epoch_train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        if accelerator.is_main_process:
            print(f"\nRunning validation...")
        
        with torch.no_grad():
            val_batch_count = 0
            for batch in tqdm(val_loader, disable=not accelerator.is_main_process):
                # Skip None batches
                if batch is None:
                    continue
                    
                history_frames = batch['history_frames']
                target_frames = batch['target_frames']
                instructions = batch['instructions']
                
                output = model(history_frames, target_frames, instructions)
                val_loss += output['loss'].item()
                val_batch_count += 1
        
        if val_batch_count > 0:
            val_loss /= val_batch_count
        else:
            val_loss = float('inf')
            print("Warning: No valid validation batches!")
        val_losses_per_epoch.append(val_loss)
        
        if accelerator.is_main_process:
            print(f"Epoch {epoch+1} - Train Loss: {epoch_train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save last checkpoint (overwrites previous last.pt)
            unwrapped_model = accelerator.unwrap_model(model)
            save_path = output_dir / "last.pt"
            save_checkpoint(
                unwrapped_model, optimizer, lr_scheduler,
                epoch + 1, global_step, str(save_path), is_best=False
            )
            
            # Save best checkpoint if validation loss improved
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_save_path = output_dir / "best.pt"
                save_checkpoint(
                    unwrapped_model, optimizer, lr_scheduler,
                    epoch + 1, global_step, str(best_save_path), is_best=True
                )
                print(f"New best model saved with val_loss: {val_loss:.4f}")
            
            # Plot loss curves
            plot_loss_curve(train_losses_per_epoch, val_losses_per_epoch, str(output_dir / "loss_curve.png"))
    
    # Training completed
    if accelerator.is_main_process:
        print("\nTraining completed!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Best checkpoint saved at: {output_dir / 'best.pt'}")
        print(f"Last checkpoint saved at: {output_dir / 'last.pt'}")
        print(f"Loss curve saved at: {output_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
