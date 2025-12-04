"""
Dataset for Something-Something V2 Future Frame Prediction
Loads video frames and instructions from classified JSONL files.
"""
import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple
import cv2
import warnings

warnings.filterwarnings('ignore')


class SomethingSomethingDataset(Dataset):
    """
    Dataset for loading Something-Something V2 videos and predicting future frames.
    
    Args:
        data_dir: Path to frame_select directory (e.g., 'data/frame_select')
        video_dir: Path to video directory (e.g., 'dataset/20bn-something-something-v2')
        split: 'train' or 'validation' (used to filter samples from JSONL)
        tasks: List of task types to include (e.g., ['move_object', 'drop_object', 'cover_object'])
        num_history_frames: Number of frames to use as history (default: 20)
        target_frame_idx: Index of target frame to predict (default: 21, 1-indexed)
        resolution: Target resolution for frames (default: 256)
    """
    
    def __init__(
        self,
        data_dir: str = 'data/frame_select',
        video_dir: str = 'dataset/20bn-something-something-v2',
        split: str = 'train',
        tasks: List[str] = None,
        num_history_frames: int = 20,
        target_frame_idx: int = 21,
        resolution: int = 256,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.video_dir = video_dir
        self.split = split
        self.tasks = tasks if tasks is not None else ['move_object', 'drop_object', 'cover_object']
        self.num_history_frames = num_history_frames
        self.target_frame_idx = target_frame_idx  # 1-indexed
        self.resolution = resolution
        
        # Load all samples from specified tasks
        self.samples = []
        self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples from {split} split with tasks: {self.tasks}")
    
    def _load_samples(self):
        """Load samples from JSONL files in frame_select directory."""
        for task in self.tasks:
            # JSONL files are named by task in frame_select directory
            jsonl_path = os.path.join(self.data_dir, f'{task}.jsonl')
            if not os.path.exists(jsonl_path):
                print(f"Warning: {jsonl_path} not found, skipping...")
                continue
            
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    sample = json.loads(line.strip())
                    # Filter by split field in the JSONL
                    if sample.get('split') == self.split:
                        # Ensure task field exists
                        if 'task' not in sample:
                            sample['task'] = task
                        self.samples.append(sample)
    
    def _load_video_frames(self, video_id: str) -> Tuple[List[Image.Image], Image.Image, bool]:
        """
        Load video frames using OpenCV (more robust than decord for corrupted videos).
        
        Returns:
            history_frames: List of PIL Images (first num_history_frames)
            target_frame: PIL Image (frame at target_frame_idx)
            success: Whether loading was successful
        """
        video_path = os.path.join(self.video_dir, f'{video_id}.webm')
        
        if not os.path.exists(video_path):
            return None, None, False
        
        cap = None
        try:
            # Use OpenCV to load video (more robust for corrupted videos)
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                return None, None, False
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Check if video has enough frames
            if total_frames < self.target_frame_idx:
                cap.release()
                return None, None, False
            
            # Calculate frame indices to sample (0-indexed)
            # We need frames 0-19 for history, and frame 20 for target (if target_frame_idx=21)
            target_index = self.target_frame_idx - 1  # Convert to 0-indexed
            
            # Load history frames ONE BY ONE
            history_frames = []
            for i in range(self.num_history_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.release()
                    return None, None, False
                
                # OpenCV loads in BGR, convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                # Resize to target resolution
                frame_pil = frame_pil.resize((self.resolution, self.resolution), Image.BILINEAR)
                history_frames.append(frame_pil)
            
            # Load target frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_index)
            ret, target_frame = cap.read()
            if not ret or target_frame is None:
                cap.release()
                return None, None, False
            
            # OpenCV loads in BGR, convert to RGB
            target_frame_rgb = cv2.cvtColor(target_frame, cv2.COLOR_BGR2RGB)
            target_frame_pil = Image.fromarray(target_frame_rgb)
            target_frame_pil = target_frame_pil.resize((self.resolution, self.resolution), Image.BILINEAR)
            
            cap.release()
            return history_frames, target_frame_pil, True
            
        except Exception:
            # Silently fail to reduce log spam
            if cap is not None:
                cap.release()
            return None, None, False
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.
        
        Returns:
            dict with keys:
                - history_frames: List of PIL Images [num_history_frames]
                - target_frame: PIL Image
                - instruction: str (natural language instruction)
                - video_id: str
                - task: str
                - label: str
            Or None if loading fails
        """
        sample = self.samples[idx]
        video_id = sample['id']
        instruction = sample['label']
        task = sample['task']
        
        # Load video frames
        history_frames, target_frame, success = self._load_video_frames(video_id)
        
        if success:
            return {
                'history_frames': history_frames,  # List of PIL Images
                'target_frame': target_frame,      # PIL Image
                'instruction': instruction,         # str
                'video_id': video_id,              # str
                'task': task,                       # str
                'label': instruction,               # str (same as instruction)
            }
        
        # Return None if loading fails, will be filtered out in collate_fn
        return None


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for DataLoader.
    Converts PIL Images to tensors and stacks them.
    Filters out None samples from failed video loading.
    
    Args:
        batch: List of samples from __getitem__ (may contain None)
        
    Returns:
        Batched dict with tensors, or None if batch is empty after filtering
    """
    # Filter out None samples
    batch = [item for item in batch if item is not None]
    
    if len(batch) == 0:
        return None
    from torchvision import transforms
    
    # Define image transformation: PIL -> Tensor [0, 1] -> Normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0, 1]
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1, 1]
    ])
    
    # Process history frames: [B, num_frames, C, H, W]
    history_frames_list = []
    for sample in batch:
        # Convert list of PIL images to tensor [num_frames, C, H, W]
        frames_tensor = torch.stack([transform(frame) for frame in sample['history_frames']])
        history_frames_list.append(frames_tensor)
    
    history_frames_batch = torch.stack(history_frames_list)  # [B, num_frames, C, H, W]
    
    # Process target frames: [B, C, H, W]
    target_frames_list = [transform(sample['target_frame']) for sample in batch]
    target_frames_batch = torch.stack(target_frames_list)  # [B, C, H, W]
    
    # Collect text instructions
    instructions = [sample['instruction'] for sample in batch]
    video_ids = [sample['video_id'] for sample in batch]
    tasks = [sample['task'] for sample in batch]
    
    return {
        'history_frames': history_frames_batch,  # [B, num_frames, C, H, W]
        'target_frames': target_frames_batch,    # [B, C, H, W]
        'instructions': instructions,             # List[str]
        'video_ids': video_ids,                  # List[str]
        'tasks': tasks,                          # List[str]
    }



