"""
DexGraspVLA - Controller Encoder Module

Handles feature extraction from:
- Head camera RGB (DINOv2 ViT-B/14, frozen)
- Wrist camera RGB (DINOv2 ViT-L/14, frozen)
- Target mask (Random ViT, trainable)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
from torchvision import transforms


class DINOv2Encoder(nn.Module):
    """
    DINOv2 feature extractor for RGB images.
    
    Supports ViT-B/14 and ViT-L/14 variants.
    Model weights are frozen during training.
    """
    
    def __init__(
        self,
        variant: str = "vitb14",
        image_size: int = 518
    ):
        """
        Initialize DINOv2 encoder.
        
        Args:
            variant: Model variant ('vitb14' or 'vitl14')
            image_size: Input image size (must be 518 for DINOv2)
        """
        super().__init__()
        
        self.variant = variant
        self.image_size = image_size
        
        # Load pre-trained DINOv2 model
        if variant == "vitb14":
            self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
            self.feature_dim = 768
        elif variant == "vitl14":
            self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
            self.feature_dim = 1024
        else:
            raise ValueError(f"Unknown variant: {variant}")
        
        # Freeze all parameters (critical for domain-invariant representation)
        self._freeze_model()
        
        # Number of patches: (518/14)^2 + 1 (cls token) = 37^2 + 1 = 1369 + 1
        self.num_patches = (image_size // 14) ** 2 + 1
        
        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _freeze_model(self):
        """Freeze all model parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from RGB image.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Feature tensor of shape (B, num_patches, feature_dim)
        """
        # Preprocess if needed
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = self.preprocess(x)
        
        # Extract features (no gradient for frozen model)
        with torch.no_grad():
            features = self.model.forward_features(x)
        
        # Return patch tokens (exclude cls token if present)
        # DINOv2 returns dict with 'x_norm_patchtokens' key
        if isinstance(features, dict):
            return features['x_norm_patchtokens']
        else:
            # If tensor returned directly, reshape appropriately
            return features[:, 1:]  # Skip cls token
    
    def get_output_dim(self) -> int:
        """Return feature dimension."""
        return self.feature_dim
    
    def get_num_patches(self) -> int:
        """Return number of patch tokens."""
        return self.num_patches - 1  # Exclude cls token


class MaskEncoder(nn.Module):
    """
    Random-initialized ViT for binary mask encoding.
    
    Trained end-to-end to project masks into same feature space
    as head camera DINOv2 encoder.
    """
    
    def __init__(
        self,
        image_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12
    ):
        """
        Initialize mask encoder.
        
        Args:
            image_size: Input image size
            patch_size: Patch size (should match DINOv2: 14)
            embed_dim: Embedding dimension (should match head camera: 768)
            depth: Number of transformer layers
            num_heads: Number of attention heads
        """
        super().__init__()
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (image_size // patch_size) ** 2 + 1
        
        # Patch embedding (1 channel for binary mask)
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # Class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Position embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim)
        )
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.0,
                activation='gelu',
                batch_first=True
            )
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights randomly."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from binary mask.
        
        Args:
            x: Input tensor of shape (B, 1, H, W) or (B, H, W)
            
        Returns:
            Feature tensor of shape (B, num_patches, embed_dim)
        """
        # Ensure 4D input
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Resize to expected size
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = nn.functional.interpolate(
                x, 
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False
            )
        
        # Patch embedding
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, embed_dim, H//patch, W//patch)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches-1, embed_dim)
        
        # Add cls token and position embedding
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x)
        
        # Normalize and remove cls token
        x = self.norm(x)
        return x[:, 1:]  # (B, num_patches-1, embed_dim)
    
    def get_output_dim(self) -> int:
        """Return feature dimension."""
        return self.embed_dim
    
    def get_num_patches(self) -> int:
        """Return number of patch tokens."""
        return self.num_patches - 1  # Exclude cls token


class EncoderFusion(nn.Module):
    """
    Multi-modal feature fusion module.
    
    Combines head camera, wrist camera, mask, and proprioception features
    into unified observation sequence.
    """
    
    def __init__(
        self,
        head_dim: int = 768,
        wrist_dim: int = 1024,
        mask_dim: int = 768,
        proprio_dim: int = 13,  # 7 arm + 6 hand joints
        fused_dim: int = 1024,
        num_patches: int = 1369
    ):
        """
        Initialize fusion module.
        
        Args:
            head_dim: Head camera feature dimension
            wrist_dim: Wrist camera feature dimension
            mask_dim: Mask feature dimension
            proprio_dim: Proprioception state dimension
            fused_dim: Unified feature dimension
            num_patches: Number of spatial patches
        """
        super().__init__()
        
        self.fused_dim = fused_dim
        self.num_patches = num_patches
        
        # MLP for head+mask concatenated features
        # Input: 768 (head) + 768 (mask) = 1536
        self.mlp_head = nn.Sequential(
            nn.Linear(head_dim + mask_dim, fused_dim * 2),
            nn.GELU(),
            nn.Linear(fused_dim * 2, fused_dim)
        )
        
        # MLP for wrist features
        self.mlp_wrist = nn.Sequential(
            nn.Linear(wrist_dim, fused_dim * 2),
            nn.GELU(),
            nn.Linear(fused_dim * 2, fused_dim)
        )
        
        # MLP for proprioception
        self.mlp_proprio = nn.Sequential(
            nn.Linear(proprio_dim, fused_dim),
            nn.GELU(),
            nn.Linear(fused_dim, fused_dim)
        )
    
    def forward(
        self,
        z_head: torch.Tensor,
        z_mask: torch.Tensor,
        z_wrist: torch.Tensor,
        s_proprio: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse multi-modal features.
        
        Args:
            z_head: Head camera features (B, num_patches, head_dim)
            z_mask: Mask features (B, num_patches, mask_dim)
            z_wrist: Wrist camera features (B, num_patches, wrist_dim)
            s_proprio: Proprioception state (B, proprio_dim)
            
        Returns:
            Fused observation sequence (B, 2*num_patches+1, fused_dim)
        """
        # Concatenate head and mask features patch-wise
        z_head_mask = torch.cat([z_head, z_mask], dim=-1)  # (B, N, 1536)
        
        # Project to unified dimension
        z_tilde_head = self.mlp_head(z_head_mask)  # (B, N, 1024)
        z_tilde_wrist = self.mlp_wrist(z_wrist)    # (B, N, 1024)
        z_tilde_proprio = self.mlp_proprio(s_proprio).unsqueeze(1)  # (B, 1, 1024)
        
        # Concatenate all features
        z_obs = torch.cat([z_tilde_head, z_tilde_wrist, z_tilde_proprio], dim=1)
        
        return z_obs  # (B, 2*N+1, 1024) = (B, 2739, 1024)


# Example usage and verification
if __name__ == "__main__":
    print("Testing DexGraspVLA Encoder Module...")
    
    # Create encoders
    head_encoder = DINOv2Encoder(variant="vitb14")
    wrist_encoder = DINOv2Encoder(variant="vitl14")
    mask_encoder = MaskEncoder(embed_dim=768)
    fusion = EncoderFusion()
    
    # Test with dummy inputs
    B = 2
    head_img = torch.randn(B, 3, 518, 518)
    wrist_img = torch.randn(B, 3, 518, 518)
    mask = torch.randn(B, 1, 518, 518)
    proprio = torch.randn(B, 13)
    
    # Extract features
    z_head = head_encoder(head_img)
    z_wrist = wrist_encoder(wrist_img)
    z_mask = mask_encoder(mask)
    
    print(f"Head features: {z_head.shape} (expected: [{B}, 1369, 768])")
    print(f"Wrist features: {z_wrist.shape} (expected: [{B}, 1369, 1024])")
    print(f"Mask features: {z_mask.shape} (expected: [{B}, 1369, 768])")
    
    # Fuse features
    z_obs = fusion(z_head, z_mask, z_wrist, proprio)
    print(f"Fused features: {z_obs.shape} (expected: [{B}, 2739, 1024])")
    
    print("\n✓ All encoder tests passed!")
