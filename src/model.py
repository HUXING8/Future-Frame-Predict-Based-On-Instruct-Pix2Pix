"""
Future Frame Prediction Model based on InstructPix2Pix
Adapts InstructPix2Pix for video future frame prediction with multi-frame history.
Uses direct concatenation of history frames (no temporal aggregator).
"""
import torch
import torch.nn as nn
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    StableDiffusionInstructPix2PixPipeline,
)
from transformers import CLIPTextModel, CLIPTokenizer
from typing import Optional, List, Dict
import numpy as np


class FutureFramePredictor(nn.Module):
    """
    Future frame prediction model based on InstructPix2Pix.
    
    Key modifications:
    1. Accepts multiple history frames (20 frames) as input
    2. Directly concatenates history frame latents (no aggregation)
    3. Uses text instruction as conditioning
    4. Predicts the 21st frame
    5. Modifies UNet input channels to handle concatenated history
    
    Args:
        pretrained_model_path: Path to InstructPix2Pix model
        num_history_frames: Number of history frames to use
        device: Device to load model on
    """
    
    def __init__(
        self,
        pretrained_model_path: str,
        num_history_frames: int = 20,
        device: str = 'cuda',
    ):
        super().__init__()
        self.device = device
        self.num_history_frames = num_history_frames
        self.latent_channels = 4  # VAE latent channels
        
        # Load InstructPix2Pix components
        print(f"Loading InstructPix2Pix from {pretrained_model_path}")
        
        # Load VAE
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_path,
            subfolder="vae"
        )
        
        # Load text encoder and tokenizer
        self.tokenizer = CLIPTokenizer.from_pretrained(
            pretrained_model_path,
            subfolder="tokenizer"
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            pretrained_model_path,
            subfolder="text_encoder"
        )
        
        # Load UNet
        self.unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_path,
            subfolder="unet"
        )
        
        # Load noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            pretrained_model_path,
            subfolder="scheduler"
        )
        
        # Modify UNet input channels for direct concatenation
        # Original: 8 channels (4 noisy + 4 condition)
        # New: 4 + (num_history_frames * 4) channels
        self._modify_unet_input_channels()
        
        # Freeze VAE and text encoder (only train UNet)
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        
        # Move to device
        self.to(device)
        
        print(f"Model loaded successfully")
        print(f"UNet input channels: {self.unet.config.in_channels}")
        print(f"History frames: {num_history_frames}, Total condition channels: {num_history_frames * 4}")
    
    def _modify_unet_input_channels(self):
        """
        Modify UNet to accept concatenated history frame latents.
        Original InstructPix2Pix: 8 channels (4 noisy + 4 condition)
        New: (4 noisy + num_history_frames * 4 condition) channels
        """
        # Calculate new input channels
        # 4 for noisy latent + (num_history_frames * 4) for history
        new_in_channels = 4 + (self.num_history_frames * self.latent_channels)
        old_in_channels = self.unet.config.in_channels
        
        print(f"Modifying UNet input channels: {old_in_channels} -> {new_in_channels}")
        
        # Get the first conv layer
        first_conv = self.unet.conv_in
        old_weight = first_conv.weight.data  # [out_channels, in_channels, kH, kW]
        
        # Create new conv layer with modified input channels
        new_conv = nn.Conv2d(
            new_in_channels,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None
        )
        
        # Initialize new weights
        # Keep the original weights for the first 4 channels (noisy latent)
        # Initialize additional channels with small random values
        with torch.no_grad():
            # Copy original weights for noisy latent channels
            new_conv.weight[:, :4, :, :] = old_weight[:, :4, :, :]
            
            # Initialize history frame channels
            # Strategy: Use the mean of the original condition channels (4:8)
            # and repeat it, with small noise for diversity
            if old_in_channels >= 8:
                original_condition_weight = old_weight[:, 4:8, :, :].mean(dim=1, keepdim=True)
                for i in range(self.num_history_frames):
                    start_idx = 4 + i * 4
                    end_idx = start_idx + 4
                    # Replicate and add small noise
                    new_conv.weight[:, start_idx:end_idx, :, :] = original_condition_weight.repeat(1, 4, 1, 1)
                    new_conv.weight[:, start_idx:end_idx, :, :] += torch.randn_like(
                        new_conv.weight[:, start_idx:end_idx, :, :]
                    ) * 0.01
            else:
                # Fallback: initialize with small random values
                new_conv.weight[:, 4:, :, :] = torch.randn_like(new_conv.weight[:, 4:, :, :]) * 0.01
            
            # Copy bias if exists
            if first_conv.bias is not None:
                new_conv.bias.data = first_conv.bias.data.clone()
        
        # Replace the first conv layer
        self.unet.conv_in = new_conv
        self.unet.config.in_channels = new_in_channels
        
        print(f"UNet first layer modified successfully")
    
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent space using VAE.
        
        Args:
            images: [B, C, H, W] or [B, T, C, H, W] in range [-1, 1]
        Returns:
            latents: [B, 4, H//8, W//8] or [B, T, 4, H//8, W//8]
        """
        original_shape = images.shape
        if len(original_shape) == 5:  # [B, T, C, H, W]
            B, T, C, H, W = original_shape
            images = images.reshape(B * T, C, H, W)
        
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        if len(original_shape) == 5:
            latents = latents.reshape(B, T, *latents.shape[1:])
        
        return latents
    
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Decode latents to image space using VAE.
        
        Args:
            latents: [B, 4, H//8, W//8]
        Returns:
            images: [B, C, H, W] in range [-1, 1]
        """
        latents = latents / self.vae.config.scaling_factor
        with torch.no_grad():
            images = self.vae.decode(latents).sample
        return images
    
    def encode_text(self, instructions: List[str]) -> torch.Tensor:
        """
        Encode text instructions using CLIP text encoder.
        
        Args:
            instructions: List of text strings
        Returns:
            text_embeddings: [B, 77, 768]
        """
        # Tokenize
        text_inputs = self.tokenizer(
            instructions,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(self.device)
        
        # Encode
        with torch.no_grad():
            text_embeddings = self.text_encoder(text_input_ids)[0]
        
        return text_embeddings
    
    def forward(
        self,
        history_frames: torch.Tensor,
        target_frame: torch.Tensor,
        instructions: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.
        
        Args:
            history_frames: [B, num_frames, C, H, W] in range [-1, 1]
            target_frame: [B, C, H, W] in range [-1, 1]
            instructions: List of text instructions (length B)
        
        Returns:
            dict with 'loss' and other metrics
        """
        batch_size = history_frames.shape[0]
        
        # 1. Encode history frames to latent space
        # Shape: [B, num_frames, 4, H//8, W//8]
        history_latents = self.encode_images(history_frames)
        
        # 2. Concatenate history latents along channel dimension
        # Shape: [B, num_frames * 4, H//8, W//8]
        B, T, C, H, W = history_latents.shape
        condition_latents = history_latents.reshape(B, T * C, H, W)
        
        # 3. Encode target frame (ground truth)
        # Shape: [B, 4, H//8, W//8]
        target_latents = self.encode_images(target_frame)
        
        # 4. Encode text instructions
        # Shape: [B, 77, 768]
        text_embeddings = self.encode_text(instructions)
        
        # 5. Sample noise and timesteps
        noise = torch.randn_like(target_latents)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=self.device
        ).long()
        
        # 6. Add noise to target latents (forward diffusion)
        noisy_latents = self.noise_scheduler.add_noise(target_latents, noise, timesteps)
        
        # 7. Concatenate noisy latents with history condition latents
        # Shape: [B, 4 + num_frames*4, H//8, W//8]
        latent_model_input = torch.cat([noisy_latents, condition_latents], dim=1)
        
        # 8. Predict noise using UNet
        noise_pred = self.unet(
            latent_model_input,
            timesteps,
            encoder_hidden_states=text_embeddings,
        ).sample
        
        # 9. Compute loss (MSE between predicted and actual noise)
        loss = nn.functional.mse_loss(noise_pred, noise)
        
        return {
            'loss': loss,
            'noise_pred': noise_pred,
            'noise': noise,
        }
    
    @torch.no_grad()
    def generate(
        self,
        history_frames: torch.Tensor,
        instructions: List[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        image_guidance_scale: float = 1.5,
    ) -> torch.Tensor:
        """
        Generate future frame given history frames and instruction.
        
        Args:
            history_frames: [B, num_frames, C, H, W] in range [-1, 1]
            instructions: List of text instructions
            num_inference_steps: Number of denoising steps
            guidance_scale: Text guidance scale
            image_guidance_scale: Image conditioning guidance scale
        
        Returns:
            predicted_frames: [B, C, H, W] in range [-1, 1]
        """
        batch_size = history_frames.shape[0]
        
        # 1. Encode history frames and concatenate
        history_latents = self.encode_images(history_frames)
        B, T, C, H, W = history_latents.shape
        condition_latents = history_latents.reshape(B, T * C, H, W)
        
        # 2. Encode text instructions
        text_embeddings = self.encode_text(instructions)
        
        # 3. Prepare latents (start from random noise)
        latent_shape = (batch_size, 4, history_frames.shape[3] // 8, history_frames.shape[4] // 8)
        latents = torch.randn(latent_shape, device=self.device)
        
        # 4. Set timesteps
        self.noise_scheduler.set_timesteps(num_inference_steps)
        
        # 5. Denoising loop
        for t in self.noise_scheduler.timesteps:
            # Concatenate condition
            latent_model_input = torch.cat([latents, condition_latents], dim=1)
            
            # Predict noise
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings,
            ).sample
            
            # Compute previous noisy sample
            latents = self.noise_scheduler.step(noise_pred, t, latents).prev_sample
        
        # 6. Decode latents to images
        predicted_frames = self.decode_latents(latents)
        
        return predicted_frames
    
    def save_pretrained(self, save_path: str):
        """Save model checkpoint."""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save UNet (trainable component)
        torch.save({
            'unet_state_dict': self.unet.state_dict(),
            'num_history_frames': self.num_history_frames,
        }, os.path.join(save_path, 'model.pt'))
        
        print(f"Model saved to {save_path}")
    
    def load_pretrained(self, load_path: str):
        """Load model checkpoint."""
        import os
        # If load_path already ends with model.pt, don't append it again
        if load_path.endswith('model.pt'):
            checkpoint_path = load_path
        else:
            checkpoint_path = os.path.join(load_path, 'model.pt')
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.unet.load_state_dict(checkpoint['unet_state_dict'])
        
        print(f"Model loaded from {checkpoint_path}")