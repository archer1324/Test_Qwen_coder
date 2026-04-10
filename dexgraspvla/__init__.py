"""
DexGraspVLA - Main Package

A Vision-Language-Action model for dexterous grasping with:
- High-level planner (Qwen-VL) for task decomposition and BBox prediction
- Low-level controller (DiT diffusion policy) for action generation
- SAM + Cutie for mask initialization and tracking
- Frozen DINOv2 encoders for domain-invariant representations
"""

__version__ = "1.0.0"
__author__ = "DexGraspVLA Team"

from .planner import HighLevelPlanner
from .controller import DINOv2Encoder, MaskEncoder, EncoderFusion, DiTPolicy
from .tracking import SAMMaskGenerator, CutieTracker, TrackingPipeline

__all__ = [
    # Planner
    "HighLevelPlanner",
    
    # Controller
    "DINOv2Encoder",
    "MaskEncoder",
    "EncoderFusion",
    "DiTPolicy",
    
    # Tracking
    "SAMMaskGenerator",
    "CutieTracker",
    "TrackingPipeline"
]
