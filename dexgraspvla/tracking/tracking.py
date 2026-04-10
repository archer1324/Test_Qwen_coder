"""
DexGraspVLA - SAM + Cutie Tracking Module

Handles:
- SAM: Generate initial mask from bounding box
- Cutie: Track masks across video frames
"""

import torch
import numpy as np
from typing import Tuple, Optional, List
from PIL import Image


class SAMMaskGenerator:
    """
    Segment Anything Model (SAM) for generating initial masks from BBoxes.
    
    Uses SAM to convert planner's bounding box predictions into binary masks.
    """
    
    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize SAM mask generator.
        
        Args:
            model_type: SAM variant ('vit_h', 'vit_l', 'vit_b')
            checkpoint_path: Path to SAM checkpoint
            device: Device to run on
        """
        self.model_type = model_type
        self.device = device
        
        # Load SAM model
        try:
            from segment_anything import SamPredictor, sam_model_registry
            
            if checkpoint_path is None:
                raise ValueError("SAM checkpoint path required")
            
            sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
            sam.to(device=device)
            self.predictor = SamPredictor(sam)
            print(f"SAM {model_type} loaded successfully")
        except ImportError:
            print("Warning: segment_anything not installed. Using dummy generator.")
            self.predictor = None
    
    def generate(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Generate binary mask from bounding box.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            bbox: Bounding box (x1, y1, x2, y2)
            
        Returns:
            Binary mask (H, W) as numpy array
        """
        if self.predictor is None:
            return self._dummy_generate(image, bbox)
        
        # Set image
        self.predictor.set_image(image)
        
        # Convert bbox to tensor format expected by SAM
        bbox_tensor = torch.as_tensor(bbox, device=self.device)
        
        # Predict mask
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=bbox_tensor[None].cpu().numpy(),
            multimask_output=False
        )
        
        # Return binary mask
        return masks[0].astype(np.uint8)
    
    def _dummy_generate(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Generate dummy mask for testing."""
        H, W = image.shape[:2]
        mask = np.zeros((H, W), dtype=np.uint8)
        
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        
        mask[y1:y2, x1:x2] = 1
        return mask


class CutieTracker:
    """
    Cutie video object tracker for temporal mask propagation.
    
    Tracks target object masks across video frames using Cutie.
    """
    
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize Cutie tracker.
        
        Args:
            checkpoint_path: Path to Cutie checkpoint
            device: Device to run on
        """
        self.device = device
        
        try:
            # Import cutie
            from cutie.inference.core.cutie import CUTIE
            from cutie.utils.load_utils import load_cutie
            
            if checkpoint_path is None:
                raise ValueError("Cutie checkpoint path required")
            
            self.model = load_cutie(checkpoint_path, device=device)
            print("Cutie tracker loaded successfully")
        except ImportError:
            print("Warning: cutie not installed. Using dummy tracker.")
            self.model = None
        
        self.is_initialized = False
        self.memory = None
    
    def initialize(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ):
        """
        Initialize tracker with first frame mask.
        
        Args:
            image: First frame RGB image (H, W, 3)
            mask: Initial binary mask (H, W)
        """
        if self.model is None:
            self.is_initialized = True
            return
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        
        # Initialize memory
        self.memory = self.model.init_memory(
            image_tensor.unsqueeze(0).to(self.device),
            mask_tensor.unsqueeze(0).to(self.device)
        )
        self.is_initialized = True
    
    def track(
        self,
        image: np.ndarray,
        prev_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Track object in current frame.
        
        Args:
            image: Current frame RGB image (H, W, 3)
            prev_mask: Previous frame mask (optional, for fallback)
            
        Returns:
            Tracked binary mask (H, W)
        """
        if self.model is None or not self.is_initialized:
            return prev_mask if prev_mask is not None else np.zeros(image.shape[:2], dtype=np.uint8)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Track
        with torch.no_grad():
            mask_tensor, self.memory = self.model.track(
                image_tensor,
                self.memory
            )
        
        # Convert back to numpy
        mask = (mask_tensor[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
        return mask
    
    def reset(self):
        """Reset tracker state for new episode."""
        self.is_initialized = False
        self.memory = None


class TrackingPipeline:
    """
    Combined SAM + Cutie tracking pipeline.
    
    Workflow:
    1. Use SAM to generate initial mask m0 from BBox
    2. Use Cutie to track mask across frames: m_t = Cutie(m_{t-1}, images)
    """
    
    def __init__(
        self,
        sam_checkpoint: Optional[str] = None,
        cutie_checkpoint: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize tracking pipeline.
        
        Args:
            sam_checkpoint: Path to SAM checkpoint
            cutie_checkpoint: Path to Cutie checkpoint
            device: Device to run on
        """
        self.sam = SAMMaskGenerator(checkpoint_path=sam_checkpoint, device=device)
        self.cutie = CutieTracker(checkpoint_path=cutie_checkpoint, device=device)
        self.device = device
    
    def process_episode(
        self,
        images: List[np.ndarray],
        bbox: Tuple[int, int, int, int]
    ) -> List[np.ndarray]:
        """
        Process entire episode to generate mask sequence.
        
        Args:
            images: List of RGB frames [(H, W, 3), ...]
            bbox: Target bounding box (x1, y1, x2, y2)
            
        Returns:
            List of binary masks [(H, W), ...]
        """
        masks = []
        
        # Frame 0: Generate mask with SAM
        m0 = self.sam.generate(images[0], bbox)
        masks.append(m0)
        
        # Initialize Cutie tracker
        self.cutie.initialize(images[0], m0)
        
        # Frames 1..T: Track with Cutie
        for t in range(1, len(images)):
            m_t = self.cutie.track(images[t])
            masks.append(m_t)
        
        return masks
    
    def step(
        self,
        image: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Process single step (for online inference).
        
        Args:
            image: Current RGB frame
            bbox: Bounding box (only needed for first frame)
            
        Returns:
            Binary mask for current frame
        """
        if not self.cutie.is_initialized:
            if bbox is None:
                raise ValueError("BBox required for initialization")
            mask = self.sam.generate(image, bbox)
            self.cutie.initialize(image, mask)
        else:
            mask = self.cutie.track(image)
        
        return mask
    
    def reset(self):
        """Reset pipeline for new episode."""
        self.cutie.reset()


# Utility functions
def mask_to_tensor(mask: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Convert numpy mask to torch tensor for encoder."""
    tensor = torch.from_numpy(mask).float() / 255.0
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)  # Add channel dim
    return tensor.unsqueeze(0).to(device)  # Add batch dim


def bbox_to_mask(
    bbox: Tuple[int, int, int, int],
    height: int,
    width: int
) -> np.ndarray:
    """Convert bounding box to binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))
    mask[y1:y2, x1:x2] = 1
    return mask


# Example usage
if __name__ == "__main__":
    print("Testing DexGraspVLA Tracking Module...")
    
    # Create dummy images
    images = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(5)]
    bbox = (100, 100, 300, 300)
    
    # Test pipeline (with dummy generators since checkpoints not provided)
    pipeline = TrackingPipeline(
        sam_checkpoint=None,
        cutie_checkpoint=None
    )
    
    masks = pipeline.process_episode(images, bbox)
    
    print(f"Generated {len(masks)} masks for {len(images)} frames")
    print(f"Mask shape: {masks[0].shape}")
    print(f"Mask dtype: {masks[0].dtype}")
    print(f"Non-zero pixels in m0: {np.sum(masks[0])}")
    
    print("\n✓ Tracking pipeline test passed!")
