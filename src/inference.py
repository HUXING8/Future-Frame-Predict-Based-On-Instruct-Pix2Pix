"""
Inference and Evaluation Script for Future Frame Prediction Model
Generates predictions and computes SSIM and PSNR metrics.
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from PIL import Image
import json
from pathlib import Path
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

from dataset import SomethingSomethingDataset, collate_fn
from model import FutureFramePredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Inference and Evaluation")
    
    # Model
    parser.add_argument("--checkpoint_path", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--pretrained_model_path", type=str, default="models/instruct-pix2pix",
                        help="Path to pretrained InstructPix2Pix model")
    
    # Data
    parser.add_argument("--data_dir", type=str, default="data/frame_select",
                        help="Path to frame_select data directory")
    parser.add_argument("--video_dir", type=str, default="dataset/20bn-something-something-v2",
                        help="Path to video directory")
    parser.add_argument("--tasks", type=str, nargs="+",
                        default=["move_object", "drop_object", "cover_object"],
                        help="Task types to evaluate")
    parser.add_argument("--split", type=str, default="validation",
                        choices=["train", "validation"],
                        help="Dataset split to use")
    
    # Generation
    parser.add_argument("--num_history_frames", type=int, default=20,
                        help="Number of history frames")
    parser.add_argument("--resolution", type=int, default=256,
                        help="Image resolution")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for inference")
    parser.add_argument("--num_inference_steps", type=int, default=50,
                        help="Number of denoising steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5,
                        help="Text guidance scale")
    parser.add_argument("--image_guidance_scale", type=float, default=1.5,
                        help="Image guidance scale")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Output directory for results")
    parser.add_argument("--num_visualize", type=int, default=50,
                        help="Number of samples to visualize")
    parser.add_argument("--save_all_predictions", action="store_true",
                        help="Save all predictions (not just visualizations)")
    
    # Other
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use")
    
    return parser.parse_args()


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    """
    Convert normalized tensor [-1, 1] to numpy array [0, 255].
    
    Args:
        image_tensor: [C, H, W] in range [-1, 1]
    Returns:
        image_array: [H, W, C] in range [0, 255]
    """
    # Denormalize from [-1, 1] to [0, 1]
    image = (image_tensor + 1.0) / 2.0
    image = torch.clamp(image, 0, 1)
    
    # Convert to numpy [H, W, C]
    image = image.cpu().permute(1, 2, 0).numpy()
    
    # Scale to [0, 255]
    image = (image * 255).astype(np.uint8)
    
    return image


def compute_metrics(pred_image: np.ndarray, gt_image: np.ndarray) -> dict:
    """
    Compute SSIM and PSNR metrics.
    
    Args:
        pred_image: Predicted image [H, W, C] in range [0, 255]
        gt_image: Ground truth image [H, W, C] in range [0, 255]
    
    Returns:
        dict with 'ssim' and 'psnr' values
    """
    # Compute SSIM
    ssim_value = ssim(
        gt_image, pred_image,
        multichannel=True,
        channel_axis=2,
        data_range=255
    )
    
    # Compute PSNR
    psnr_value = psnr(gt_image, pred_image, data_range=255)
    
    return {
        'ssim': float(ssim_value),
        'psnr': float(psnr_value),
    }


def visualize_prediction(
    history_frames: torch.Tensor,
    gt_frame: torch.Tensor,
    pred_frame: torch.Tensor,
    instruction: str,
    video_id: str,
    save_path: str,
):
    """
    Create visualization comparing ground truth and prediction.
    
    Args:
        history_frames: [T, C, H, W] history frames
        gt_frame: [C, H, W] ground truth frame
        pred_frame: [C, H, W] predicted frame
        instruction: Text instruction
        video_id: Video ID
        save_path: Path to save visualization
    """
    # Select a few history frames to display (first, middle, last)
    num_history = history_frames.shape[0]
    selected_indices = [0, num_history // 2, num_history - 1]
    
    # Create figure
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # Plot selected history frames
    for i, idx in enumerate(selected_indices):
        history_img = denormalize_image(history_frames[idx])
        axes[i].imshow(history_img)
        axes[i].set_title(f'History Frame {idx+1}')
        axes[i].axis('off')
    
    # Plot ground truth
    gt_img = denormalize_image(gt_frame)
    axes[3].imshow(gt_img)
    axes[3].set_title('Ground Truth (Frame 21)')
    axes[3].axis('off')
    
    # Plot prediction
    pred_img = denormalize_image(pred_frame)
    axes[4].imshow(pred_img)
    axes[4].set_title('Prediction (Frame 21)')
    axes[4].axis('off')
    
    # Add title with instruction
    fig.suptitle(f'Video ID: {video_id}\nInstruction: {instruction}', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def evaluate(args):
    """Run evaluation on validation set."""
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    if args.save_all_predictions:
        pred_dir = output_dir / "predictions"
        pred_dir.mkdir(exist_ok=True)
    
    # Load dataset
    print(f"Loading {args.split} dataset...")
    dataset = SomethingSomethingDataset(
        data_dir=args.data_dir,
        video_dir=args.video_dir,
        split=args.split,
        tasks=args.tasks,
        num_history_frames=args.num_history_frames,
        resolution=args.resolution,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # Load model
    print(f"Loading model from {args.checkpoint_path}...")
    model = FutureFramePredictor(
        pretrained_model_path=args.pretrained_model_path,
        num_history_frames=args.num_history_frames,
        device=args.device,
    )
    model.load_pretrained(args.checkpoint_path)
    model.eval()
    
    # Evaluation
    print(f"\nStarting evaluation on {len(dataset)} samples...")
    
    all_metrics = []
    task_metrics = {task: [] for task in args.tasks}
    num_visualized = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader)):
            history_frames = batch['history_frames'].to(args.device)  # [B, T, C, H, W]
            target_frames = batch['target_frames'].to(args.device)     # [B, C, H, W]
            instructions = batch['instructions']
            video_ids = batch['video_ids']
            tasks = batch['tasks']
            
            # Generate predictions
            pred_frames = model.generate(
                history_frames,
                instructions,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                image_guidance_scale=args.image_guidance_scale,
            )
            
            # Process each sample in batch
            for i in range(len(instructions)):
                # Convert to numpy
                gt_img = denormalize_image(target_frames[i])
                pred_img = denormalize_image(pred_frames[i])
                
                # Compute metrics
                metrics = compute_metrics(pred_img, gt_img)
                metrics['video_id'] = video_ids[i]
                metrics['task'] = tasks[i]
                metrics['instruction'] = instructions[i]
                
                all_metrics.append(metrics)
                task_metrics[tasks[i]].append(metrics)
                
                # Save visualization
                if num_visualized < args.num_visualize:
                    vis_path = vis_dir / f"{video_ids[i]}.png"
                    visualize_prediction(
                        history_frames[i].cpu(),
                        target_frames[i].cpu(),
                        pred_frames[i].cpu(),
                        instructions[i],
                        video_ids[i],
                        str(vis_path),
                    )
                    num_visualized += 1
                
                # Save prediction
                if args.save_all_predictions:
                    pred_pil = Image.fromarray(pred_img)
                    pred_pil.save(pred_dir / f"{video_ids[i]}_pred.png")
                    gt_pil = Image.fromarray(gt_img)
                    gt_pil.save(pred_dir / f"{video_ids[i]}_gt.png")
    
    # Compute aggregate metrics
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    # Overall metrics
    avg_ssim = np.mean([m['ssim'] for m in all_metrics])
    avg_psnr = np.mean([m['psnr'] for m in all_metrics])
    std_ssim = np.std([m['ssim'] for m in all_metrics])
    std_psnr = np.std([m['psnr'] for m in all_metrics])
    
    print(f"\nOverall Metrics ({len(all_metrics)} samples):")
    print(f"  SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}")
    print(f"  PSNR: {avg_psnr:.2f} ± {std_psnr:.2f}")
    
    # Per-task metrics
    results = {
        'overall': {
            'ssim_mean': float(avg_ssim),
            'ssim_std': float(std_ssim),
            'psnr_mean': float(avg_psnr),
            'psnr_std': float(std_psnr),
            'num_samples': len(all_metrics),
        },
        'per_task': {},
        'all_samples': all_metrics,
    }
    
    for task in args.tasks:
        if len(task_metrics[task]) > 0:
            task_ssim = np.mean([m['ssim'] for m in task_metrics[task]])
            task_psnr = np.mean([m['psnr'] for m in task_metrics[task]])
            task_ssim_std = np.std([m['ssim'] for m in task_metrics[task]])
            task_psnr_std = np.std([m['psnr'] for m in task_metrics[task]])
            
            print(f"\n{task} ({len(task_metrics[task])} samples):")
            print(f"  SSIM: {task_ssim:.4f} ± {task_ssim_std:.4f}")
            print(f"  PSNR: {task_psnr:.2f} ± {task_psnr_std:.2f}")
            
            results['per_task'][task] = {
                'ssim_mean': float(task_ssim),
                'ssim_std': float(task_ssim_std),
                'psnr_mean': float(task_psnr),
                'psnr_std': float(task_psnr_std),
                'num_samples': len(task_metrics[task]),
            }
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_dir}")
    print(f"  - Metrics: {results_path}")
    print(f"  - Visualizations: {vis_dir} ({num_visualized} samples)")
    if args.save_all_predictions:
        print(f"  - All predictions: {pred_dir}")
    
    print("\n" + "="*50)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
