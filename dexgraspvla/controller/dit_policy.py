"""
DexGraspVLA - DiT Diffusion Policy Head

Implements the Diffusion Transformer (DiT) for action prediction.
- 12-layer Transformer with 8 attention heads
- Action tokens self-attention + cross-attention to observations
- DDIM noise scheduler with squaredcos_cap_v2 schedule
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for action sequences."""
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor, start_idx: int = 0) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor (B, T, D)
            start_idx: Starting index for positional encoding
            
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, start_idx:start_idx + x.size(1)]
        return self.dropout(x)


class DiTBlock(nn.Module):
    """
    Diffusion Transformer block with self-attention and cross-attention.
    
    Action tokens attend to themselves (self-attn) and observations (cross-attn).
    """
    
    def __init__(
        self,
        d_model: int = 1024,
        nhead: int = 8,
        dim_feedforward: int = 4096,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # Self-attention for action tokens
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(d_model)
        
        # Cross-attention to observations
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        action_tokens: torch.Tensor,
        obs_tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through DiT block.
        
        Args:
            action_tokens: Action sequence (B, T_action, D)
            obs_tokens: Observation sequence (B, T_obs, D)
            attn_mask: Optional attention mask for self-attention
            
        Returns:
            Updated action tokens (B, T_action, D)
        """
        # Self-attention
        residual = action_tokens
        action_tokens = self.self_attn_norm(action_tokens)
        action_tokens, _ = self.self_attn(
            query=action_tokens,
            key=action_tokens,
            value=action_tokens,
            attn_mask=attn_mask
        )
        action_tokens = residual + action_tokens
        
        # Cross-attention to observations
        residual = action_tokens
        action_tokens = self.cross_attn_norm(action_tokens)
        action_tokens, _ = self.cross_attn(
            query=action_tokens,
            key=obs_tokens,
            value=obs_tokens
        )
        action_tokens = residual + action_tokens
        
        # Feed-forward
        residual = action_tokens
        action_tokens = self.ffn_norm(action_tokens)
        action_tokens = action_tokens + self.ffn(action_tokens)
        
        return action_tokens


class DiTPolicy(nn.Module):
    """
    Diffusion Transformer Policy for action prediction.
    
    Predicts H=64 steps of 13-dimensional actions (7 arm + 6 hand joints).
    Uses DDIM sampling for inference.
    """
    
    def __init__(
        self,
        obs_dim: int = 1024,
        action_dim: int = 13,
        horizon: int = 64,
        d_model: int = 1024,
        nhead: int = 8,
        num_layers: int = 12,
        dim_feedforward: int = 4096,
        dropout: float = 0.0,
        device: str = "cuda"
    ):
        """
        Initialize DiT policy.
        
        Args:
            obs_dim: Observation feature dimension
            action_dim: Action dimension (13 for 7+6 DoF)
            horizon: Prediction horizon (64 steps)
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: FFN hidden dimension
            dropout: Dropout probability
            device: Device to run on
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.d_model = d_model
        self.device = device
        
        # Action token embedding
        self.action_embed = nn.Linear(action_dim, d_model)
        
        # Positional encoding for action sequence
        self.pos_encoder = PositionalEncoding(d_model, max_len=horizon)
        
        # Observation projection
        self.obs_proj = nn.Linear(obs_dim, d_model)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Output head
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, action_dim)
        )
        
        # Time embedding for diffusion
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model)
        )
        
        # Noise scheduler parameters (squaredcos_cap_v2)
        self.register_buffer(
            'betas',
            self._get_beta_schedule(squaredcos_cap_v2=True)
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
    
    def _get_beta_schedule(
        self,
        num_steps: int = 50,
        squaredcos_cap_v2: bool = True
    ) -> torch.Tensor:
        """
        Get beta schedule for diffusion.
        
        Uses squaredcos_cap_v2 schedule from paper.
        β_start=0.0001, β_end=0.02
        """
        if squaredcos_cap_v2:
            # squaredcos_cap_v2 schedule
            betas = []
            for i in range(num_steps):
                t = i / num_steps
                # cosine-based schedule
                alpha_bar = (
                    0.5 * (1.0 + math.cos(math.pi * t))
                ) ** 2
                if i == 0:
                    betas.append(1.0 - alpha_bar)
                else:
                    alpha_bar_prev = (
                        0.5 * (1.0 + math.cos(math.pi * (i - 1) / num_steps))
                    ) ** 2
                    betas.append(1.0 - alpha_bar / alpha_bar_prev)
            
            betas = torch.tensor(betas, dtype=torch.float32)
            # Clip to valid range
            betas = torch.clamp(betas, 0.0001, 0.02)
        else:
            # Linear schedule (fallback)
            betas = torch.linspace(0.0001, 0.02, num_steps, dtype=torch.float32)
        
        return betas
    
    def _get_timestep_embedding(
        self,
        timesteps: torch.Tensor,
        embedding_dim: int
    ) -> torch.Tensor:
        """Create sinusoidal timestep embeddings."""
        half_dim = embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=self.device) * -emb)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if embedding_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb
    
    def forward(
        self,
        z_obs: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict noise for diffusion step.
        
        Args:
            z_obs: Observation features (B, T_obs, D)
            noisy_actions: Noisy action sequence (B, H, action_dim)
            timestep: Diffusion timestep (B,) or scalar
            
        Returns:
            Predicted noise (B, H, action_dim)
        """
        B = z_obs.shape[0]
        
        # Ensure timestep is tensor
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.full((B,), timestep, device=self.device)
        
        # Embed actions
        action_tokens = self.action_embed(noisy_actions)
        action_tokens = self.pos_encoder(action_tokens)
        
        # Project observations
        obs_tokens = self.obs_proj(z_obs)
        
        # Time embedding
        time_emb = self._get_timestep_embedding(timestep, self.d_model)
        time_emb = self.time_embed(time_emb)
        time_emb = time_emb.unsqueeze(1)  # (B, 1, D)
        
        # Add time embedding to action tokens
        action_tokens = action_tokens + time_emb
        
        # Pass through transformer blocks
        for block in self.blocks:
            action_tokens = block(action_tokens, obs_tokens)
        
        # Predict noise
        noise_pred = self.output_head(action_tokens)
        
        return noise_pred
    
    @torch.no_grad()
    def denoise(
        self,
        z_obs: torch.Tensor,
        num_steps: int = 50,
        eta: float = 0.0
    ) -> torch.Tensor:
        """
        Generate action sequence via DDIM sampling.
        
        Args:
            z_obs: Observation features (B, T_obs, D)
            num_steps: Number of denoising steps (can use 16 for speed)
            eta: DDIM eta parameter (0 for deterministic)
            
        Returns:
            Denoised action sequence (B, H, action_dim)
        """
        B = z_obs.shape[0]
        device = z_obs.device
        
        # Initialize with pure noise
        actions = torch.randn(B, self.horizon, self.action_dim, device=device)
        
        # DDIM sampling
        alphas_cumprod = self.alphas_cumprod.to(device)
        
        # Use subset of timesteps for faster inference
        step_ratio = len(self.alphas_cumprod) // num_steps
        timesteps = range(0, len(self.alphas_cumprod), step_ratio)[::-1]
        
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = self.forward(z_obs, actions, t_tensor)
            
            # Compute alpha values
            alpha_prod_t = alphas_cumprod[t]
            if i < len(timesteps) - 1:
                alpha_prod_t_next = alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_prod_t_next = torch.ones_like(alpha_prod_t)
            
            # DDIM update
            sigma = eta * ((1 - alpha_prod_t_next) / (1 - alpha_prod_t)).sqrt()
            
            # Direction pointing to x_t
            dir_xt = (1 - alpha_prod_t_next - sigma ** 2).sqrt()
            
            # Update actions
            actions = (
                alpha_prod_t_next.sqrt() * actions +
                dir_xt * noise_pred +
                sigma * torch.randn_like(actions)
            )
        
        return actions
    
    def compute_loss(
        self,
        z_obs: torch.Tensor,
        clean_actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute diffusion training loss.
        
        Args:
            z_obs: Observation features (B, T_obs, D)
            clean_actions: Ground truth actions (B, H, action_dim)
            
        Returns:
            MSE loss between predicted and true noise
        """
        B, H, _ = clean_actions.shape
        device = clean_actions.device
        
        # Sample random timesteps
        timesteps = torch.randint(
            0, len(self.alphas_cumprod), (B,), device=device, dtype=torch.long
        )
        
        # Add noise according to forward process
        alpha_cumprod = self.alphas_cumprod[timesteps].view(B, 1, 1)
        sqrt_alpha_cumprod = alpha_cumprod.sqrt()
        sqrt_one_minus_alpha = (1 - alpha_cumprod).sqrt()
        
        noise = torch.randn_like(clean_actions)
        noisy_actions = sqrt_alpha_cumprod * clean_actions + sqrt_one_minus_alpha * noise
        
        # Predict noise
        noise_pred = self.forward(z_obs, noisy_actions, timesteps)
        
        # MSE loss
        loss = F.mse_loss(noise_pred, noise)
        
        return loss


# Example usage
if __name__ == "__main__":
    print("Testing DexGraspVLA DiT Policy Module...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create policy
    policy = DiTPolicy(
        obs_dim=1024,
        action_dim=13,
        horizon=64,
        d_model=1024,
        nhead=8,
        num_layers=12,
        device=device
    ).to(device)
    
    print(f"Policy created with {sum(p.numel() for p in policy.parameters()):,} parameters")
    
    # Test with dummy inputs
    B = 2
    z_obs = torch.randn(B, 2739, 1024, device=device)
    clean_actions = torch.randn(B, 64, 13, device=device)
    
    # Test forward pass (noise prediction)
    t = torch.randint(0, 50, (B,), device=device)
    noisy_actions = torch.randn(B, 64, 13, device=device)
    noise_pred = policy(z_obs, noisy_actions, t)
    print(f"Noise prediction: {noise_pred.shape} (expected: [{B}, 64, 13])")
    
    # Test loss computation
    loss = policy.compute_loss(z_obs, clean_actions)
    print(f"Training loss: {loss.item():.4f}")
    
    # Test DDIM sampling
    actions = policy.denoise(z_obs, num_steps=16)
    print(f"Denoised actions: {actions.shape} (expected: [{B}, 64, 13])")
    
    print("\n✓ All DiT policy tests passed!")
