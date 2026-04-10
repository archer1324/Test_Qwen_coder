"""
DexGraspVLA - Training Script

Training configuration:
- 8× NVIDIA A800 (80GB)
- Mixed precision: bfloat16
- Optimizer: FusedAdamW
- Learning rate: 1e-4 with cosine decay + 2000 warmup steps
- Batch size: 48 per GPU (total 384)
- Epochs: 84
- Training time: < 1 day
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import numpy as np
from tqdm import tqdm
from typing import Dict, Any, Optional
import json

# Import DexGraspVLA modules
from controller.encoder import DINOv2Encoder, MaskEncoder, EncoderFusion
from controller.dit_policy import DiTPolicy
from tracking.tracking import mask_to_tensor


class DexGraspVLADataset(Dataset):
    """
    Dataset for DexGraspVLA training.
    
    Expected data format per episode:
    - head_images: List of RGB frames
    - wrist_images: List of RGB frames  
    - masks: List of binary masks
    - proprio_states: List of joint angles (13 DoF)
    - actions: List of action vectors (13 DoF)
    """
    
    def __init__(
        self,
        data_dir: str,
        horizon: int = 64,
        image_size: int = 518,
        augment_color: bool = True
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing preprocessed episodes
            horizon: Action prediction horizon
            image_size: Image resize dimension
            augment_color: Whether to apply color jitter augmentation
        """
        self.data_dir = data_dir
        self.horizon = horizon
        self.image_size = image_size
        self.augment_color = augment_color
        
        # Load episode metadata
        self.episodes = self._load_episodes()
        
        # Color jitter parameters (only augmentation applied)
        if augment_color:
            from torchvision import transforms
            self.color_jitter = transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.1
            )
        else:
            self.color_jitter = None
    
    def _load_episodes(self) -> list:
        """Load episode file paths."""
        episodes = []
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.npz'):
                episodes.append(os.path.join(self.data_dir, filename))
        return sorted(episodes)
    
    def __len__(self) -> int:
        return len(self.episodes)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single training sample.
        
        Returns:
            Dictionary with:
            - head_imgs: (horizon, 3, image_size, image_size)
            - wrist_imgs: (horizon, 3, image_size, image_size)
            - masks: (horizon, 1, image_size, image_size)
            - proprio: (horizon, 13)
            - actions: (horizon, 13)
        """
        # Load episode
        data = np.load(self.episodes[idx])
        
        # Randomly sample starting frame
        episode_len = len(data['actions'])
        max_start = max(0, episode_len - self.horizon)
        start = np.random.randint(0, max_start + 1) if max_start > 0 else 0
        
        # Extract sequence
        head_imgs = []
        wrist_imgs = []
        masks = []
        proprio = []
        actions = []
        
        for t in range(start, min(start + self.horizon, episode_len)):
            # Load and preprocess images
            head_img = data['head_images'][t]
            wrist_img = data['wrist_images'][t]
            mask = data['masks'][t]
            
            # Apply color augmentation (no geometric transforms!)
            if self.augment_color and self.color_jitter:
                from PIL import Image
                head_img = np.array(self.color_jitter(Image.fromarray(head_img)))
                wrist_img = np.array(self.color_jitter(Image.fromarray(wrist_img)))
            
            head_imgs.append(head_img)
            wrist_imgs.append(wrist_img)
            masks.append(mask)
            proprio.append(data['proprio_states'][t])
            actions.append(data['actions'][t])
        
        # Pad if necessary
        seq_len = len(actions)
        if seq_len < self.horizon:
            pad_len = self.horizon - seq_len
            head_imgs.extend([head_imgs[-1]] * pad_len)
            wrist_imgs.extend([wrist_imgs[-1]] * pad_len)
            masks.extend([masks[-1]] * pad_len)
            proprio.extend([proprio[-1]] * pad_len)
            actions.extend([actions[-1]] * pad_len)
        
        # Convert to tensors
        sample = {
            'head_imgs': torch.from_numpy(np.stack(head_imgs)).permute(0, 3, 1, 2).float() / 255.0,
            'wrist_imgs': torch.from_numpy(np.stack(wrist_imgs)).permute(0, 3, 1, 2).float() / 255.0,
            'masks': torch.from_numpy(np.stack(masks)).unsqueeze(1).float() / 255.0,
            'proprio': torch.from_numpy(np.stack(proprio)).float(),
            'actions': torch.from_numpy(np.stack(actions)).float()
        }
        
        return sample


class DexGraspVLATrainer:
    """
    Trainer for DexGraspVLA policy.
    
    Handles:
    - Multi-GPU distributed training
    - Mixed precision (bfloat16)
    - Learning rate scheduling with warmup
    - Checkpointing
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        device: str = "cuda"
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration dictionary
            device: Device to run on
        """
        self.config = config
        self.device = device
        self.global_step = 0
        
        # Build model components
        self._build_model()
        
        # Build optimizer and scheduler
        self._build_optimizer()
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.get('use_amp', True))
    
    def _build_model(self):
        """Build policy network."""
        cfg = self.config
        
        # Encoders (DINOv2 frozen, mask encoder trainable)
        self.head_encoder = DINOv2Encoder(
            variant=cfg.get('head_encoder_variant', 'vitb14'),
            image_size=cfg.get('image_size', 518)
        ).to(self.device)
        
        self.wrist_encoder = DINOv2Encoder(
            variant=cfg.get('wrist_encoder_variant', 'vitl14'),
            image_size=cfg.get('image_size', 518)
        ).to(self.device)
        
        self.mask_encoder = MaskEncoder(
            embed_dim=768,  # Match head encoder output
            image_size=cfg.get('image_size', 518)
        ).to(self.device)
        
        # Fusion module
        self.fusion = EncoderFusion(
            head_dim=768,
            wrist_dim=1024,
            mask_dim=768,
            proprio_dim=13,
            fused_dim=1024
        ).to(self.device)
        
        # DiT policy
        self.policy = DiTPolicy(
            obs_dim=1024,
            action_dim=13,
            horizon=cfg.get('horizon', 64),
            d_model=1024,
            nhead=8,
            num_layers=12,
            device=self.device
        ).to(self.device)
        
        # Count trainable parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,} (~{trainable_params/1e6:.1f}M)")
    
    def parameters(self):
        """Get all trainable parameters."""
        params = []
        params.extend(self.mask_encoder.parameters())
        params.extend(self.fusion.parameters())
        params.extend(self.policy.parameters())
        return params
    
    def _build_optimizer(self):
        """Build optimizer and learning rate scheduler."""
        cfg = self.config
        
        # Optimizer
        self.optimizer = AdamW(
            self.parameters(),
            lr=cfg.get('learning_rate', 1e-4),
            betas=cfg.get('betas', [0.95, 0.999]),
            weight_decay=cfg.get('weight_decay', 1e-4),
            fused=True  # Use fused AdamW for speed
        )
        
        # Scheduler with warmup
        warmup_steps = cfg.get('warmup_steps', 2000)
        total_steps = cfg.get('total_steps', 100000)
        
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=0.0
        )
        
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps]
        )
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> float:
        """
        Single training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Loss value
        """
        B, H, *_ = batch['actions'].shape
        
        # Extract features (DINOv2 frozen, no grad needed)
        with torch.no_grad():
            # Reshape for batch processing
            head_imgs_flat = batch['head_imgs'].view(B * H, 3, 518, 518)
            wrist_imgs_flat = batch['wrist_imgs'].view(B * H, 3, 518, 518)
            masks_flat = batch['masks'].view(B * H, 1, 518, 518)
            
            z_head = self.head_encoder(head_imgs_flat)
            z_wrist = self.wrist_encoder(wrist_imgs_flat)
            z_mask = self.mask_encoder(masks_flat)
            
            # Reshape back to (B, H, N, D)
            z_head = z_head.view(B, H, 1369, 768)
            z_wrist = z_wrist.view(B, H, 1369, 1024)
            z_mask = z_mask.view(B, H, 1369, 768)
        
        # Compute loss for each timestep
        total_loss = 0.0
        
        for t in range(H):
            # Fuse features at timestep t
            z_obs_t = self.fusion(
                z_head[:, t],      # (B, N, 768)
                z_mask[:, t],      # (B, N, 768)
                z_wrist[:, t],     # (B, N, 1024)
                batch['proprio'][:, t]  # (B, 13)
            )  # (B, 2739, 1024)
            
            # Get action chunk starting at t
            actions_chunk = batch['actions'][:, t:t+H]  # (B, H, 13)
            
            # Pad if necessary
            if actions_chunk.shape[1] < H:
                pad_len = H - actions_chunk.shape[1]
                actions_chunk = torch.cat([
                    actions_chunk,
                    actions_chunk[:, -1:].repeat(1, pad_len, 1)
                ], dim=1)
            
            # Compute diffusion loss
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss = self.policy.compute_loss(z_obs_t, actions_chunk)
            
            total_loss += loss.item()
            
            # Backward pass
            self.scaler.scale(loss).backward()
        
        # Update weights
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad()
        
        self.global_step += 1
        
        return total_loss / H
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        num_batches: int = 10
    ) -> float:
        """Evaluate policy on validation set."""
        self.policy.eval()
        
        total_loss = 0.0
        count = 0
        
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break
            
            B, H, *_ = batch['actions'].shape
            
            # Move to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Similar to train_step but without backward
            with torch.no_grad():
                head_imgs_flat = batch['head_imgs'].view(B * H, 3, 518, 518)
                wrist_imgs_flat = batch['wrist_imgs'].view(B * H, 3, 518, 518)
                masks_flat = batch['masks'].view(B * H, 1, 518, 518)
                
                z_head = self.head_encoder(head_imgs_flat)
                z_wrist = self.wrist_encoder(wrist_imgs_flat)
                z_mask = self.mask_encoder(masks_flat)
                
                z_head = z_head.view(B, H, 1369, 768)
                z_wrist = z_wrist.view(B, H, 1369, 1024)
                z_mask = z_mask.view(B, H, 1369, 768)
            
            episode_loss = 0.0
            for t in range(min(H, 10)):  # Evaluate first 10 timesteps
                z_obs_t = self.fusion(
                    z_head[:, t],
                    z_mask[:, t],
                    z_wrist[:, t],
                    batch['proprio'][:, t]
                )
                
                actions_chunk = batch['actions'][:, t:t+H]
                if actions_chunk.shape[1] < H:
                    pad_len = H - actions_chunk.shape[1]
                    actions_chunk = torch.cat([
                        actions_chunk,
                        actions_chunk[:, -1:].repeat(1, pad_len, 1)
                    ], dim=1)
                
                loss = self.policy.compute_loss(z_obs_t, actions_chunk)
                episode_loss += loss.item()
            
            total_loss += episode_loss / min(H, 10)
            count += 1
        
        self.policy.train()
        return total_loss / count if count > 0 else float('inf')
    
    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            'global_step': self.global_step,
            'mask_encoder': self.mask_encoder.state_dict(),
            'fusion': self.fusion.state_dict(),
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.global_step = checkpoint['global_step']
        self.mask_encoder.load_state_dict(checkpoint['mask_encoder'])
        self.fusion.load_state_dict(checkpoint['fusion'])
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        print(f"Checkpoint loaded from {path}")


def main():
    """Main training function."""
    # Configuration (aligned with paper)
    config = {
        # Data
        'data_dir': './data/dexgraspvla',
        'image_size': 518,
        'horizon': 64,
        
        # Model
        'head_encoder_variant': 'vitb14',
        'wrist_encoder_variant': 'vitl14',
        
        # Training
        'batch_size': 48,
        'learning_rate': 1e-4,
        'betas': [0.95, 0.999],
        'weight_decay': 1e-4,
        'warmup_steps': 2000,
        'epochs': 84,
        'use_amp': True,
        
        # Logging
        'log_interval': 100,
        'eval_interval': 1000,
        'checkpoint_dir': './checkpoints'
    }
    
    # Calculate total steps
    # Assuming ~2000 episodes, 75 steps each, batch_size=384 (8 GPUs × 48)
    num_samples = 2000 * 75
    steps_per_epoch = num_samples // config['batch_size'] // 8  # 8 GPUs
    config['total_steps'] = steps_per_epoch * config['epochs']
    
    print("DexGraspVLA Training Configuration:")
    print(json.dumps(config, indent=2))
    
    # Initialize trainer
    trainer = DexGraspVLATrainer(config)
    
    # Create datasets
    train_dataset = DexGraspVLADataset(
        data_dir=os.path.join(config['data_dir'], 'train'),
        horizon=config['horizon'],
        image_size=config['image_size']
    )
    
    val_dataset = DexGraspVLADataset(
        data_dir=os.path.join(config['data_dir'], 'val'),
        horizon=config['horizon'],
        image_size=config['image_size'],
        augment_color=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total training steps: {config['total_steps']}")
    
    # Training loop
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    
    for epoch in range(config['epochs']):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{config['epochs']}")
        print(f"{'='*50}")
        
        trainer.policy.train()
        pbar = tqdm(train_loader, desc="Training")
        
        for batch in pbar:
            # Move to device
            batch = {k: v.to(trainer.device) for k, v in batch.items()}
            
            # Training step
            loss = trainer.train_step(batch)
            
            # Logging
            if trainer.global_step % config['log_interval'] == 0:
                pbar.set_postfix({'loss': f'{loss:.4f}'})
            
            # Evaluation
            if trainer.global_step % config['eval_interval'] == 0:
                val_loss = trainer.evaluate(val_loader)
                print(f"Validation loss: {val_loss:.4f}")
                
                # Save checkpoint
                ckpt_path = os.path.join(
                    config['checkpoint_dir'],
                    f'checkpoint_step{trainer.global_step}.pt'
                )
                trainer.save_checkpoint(ckpt_path)
        
        # End of epoch summary
        avg_loss = trainer.evaluate(train_loader, num_batches=10)
        print(f"Epoch {epoch + 1} average training loss: {avg_loss:.4f}")
    
    # Save final checkpoint
    final_ckpt = os.path.join(config['checkpoint_dir'], 'checkpoint_final.pt')
    trainer.save_checkpoint(final_ckpt)
    print("\n✓ Training completed!")


if __name__ == "__main__":
    main()
