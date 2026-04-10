# DexGraspVLA

**DexGraspVLA**: A Vision-Language-Action model for zero-shot dexterous grasping in cluttered home environments.

## Overview

This repository implements the DexGraspVLA system as described in the paper. The architecture uses frozen foundation models to convert visual/language inputs into domain-invariant representations, then trains a diffusion policy on top for robust action generation.

```
User Instruction → [Planner (Qwen-VL)] → Grasp Instruction + BBox
                          ↓
                 [SAM] → Initial Mask m0
                          ↓
                 [Cutie] → Temporal Masks m_t
                          ↓
[Controller] ← DINOv2 Features + Proprioception + Mask Features
                          ↓
           [DiT Diffusion Policy] → 64-Step Action Chunk
                          ↓
           Execute First 6 Steps → Environment Step → Closed-Loop Retry
```

## Architecture

### High-Level Planner
- **Model**: Qwen2.5-VL-7B-Instruct (or 72B for long-horizon tasks)
- **Input**: User prompt + cropped head camera image
- **Output**: Grasp instruction (natural language) + 2D bounding box
- **Sub-tasks**: 
  1. Instruction proposal
  2. BBox prediction (>98% accuracy required)
  3. Grasp verification
  4. Task completion check

### Low-Level Controller

#### Feature Extraction
| Modality | Encoder | Output | Trainable |
|----------|---------|--------|-----------|
| Head RGB | DINOv2 ViT-B/14 | 1369×768 | ❌ Frozen |
| Wrist RGB | DINOv2 ViT-L/14 | 1369×1024 | ❌ Frozen |
| Target Mask | Random ViT | 1369×768 | ✅ Trainable |

#### Feature Fusion
```python
# Patch-wise concatenation and MLP projection
z_head_mask = concat(z_head, z_mask)  # 1369×1536
z_tilde_h = MLP_h(z_head_mask)         # 1369×1024
z_tilde_w = MLP_w(z_wrist)             # 1369×1024
z_tilde_s = MLP_s(proprio)             # 1×1024
z_obs = concat(z_tilde_h, z_tilde_w, z_tilde_s)  # 2739×1024
```

#### DiT Diffusion Policy
- **Structure**: 12-layer Transformer, 8 attention heads
- **Action Horizon**: 64 steps (execute first 6, receding horizon control)
- **Action Dimension**: 13 (7 arm joints + 6 hand joints)
- **Noise Schedule**: DDIM, 50 steps, squaredcos_cap_v2
- **Training Loss**: MSE(ε_pred, ε)

## Installation

```bash
# Create environment
conda create -n dexgraspvla python=3.10
conda activate dexgraspvla

# Install PyTorch (CUDA 11.8+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install core dependencies
pip install transformers pillow numpy tqdm

# Install SAM (Segment Anything)
pip install segment-anything

# Install Cutie (video object tracking)
git clone https://github.com/hkchengrex/Cutie.git
cd Cutie && pip install -e .

# Install DexGraspVLA
cd /path/to/dexgraspvla
pip install -e .
```

## Data Preparation

###数据采集设置
- **Robot**: RealMan RM75-6F (7DoF arm) + PsiBot G0-R (6DoF hand)
- **Cameras**: D435 (head), D405C (wrist)
- **Control Frequency**: 20 Hz
- **Demonstration**: Kinesthetic teaching
- **Dataset**: 2,094 successful episodes, 36 object categories, ~6 objects/scene

### 离线预处理
```python
from dexgraspvla.tracking import TrackingPipeline

# Initialize tracking pipeline
pipeline = TrackingPipeline(
    sam_checkpoint='path/to/sam_vit_h.pth',
    cutie_checkpoint='path/to/cutie.pth'
)

# Process episode
images = [...]  # List of RGB frames
bbox = (x1, y1, x2, y2)  # From planner
masks = pipeline.process_episode(images, bbox)

# Save preprocessed data
np.savez('episode_001.npz',
    head_images=head_imgs,
    wrist_images=wrist_imgs,
    masks=masks,
    proprio_states=joint_angles,
    actions=action_labels
)
```

## Training

### Configuration (Aligned with Paper)
| Parameter | Value |
|-----------|-------|
| Hardware | 8× NVIDIA A800 (80GB) |
| Mixed Precision | bfloat16 |
| Optimizer | FusedAdamW |
| Learning Rate | 1e-4 (cosine decay + 2000 warmup) |
| Batch Size | 48 per GPU (total 384) |
| Epochs | 84 |
| Training Time | < 1 day |
| Trainable Params | ~163M |

### Run Training
```bash
python train.py \
    --data_dir ./data/dexgraspvla \
    --batch_size 48 \
    --epochs 84 \
    --lr 1e-4 \
    --checkpoint_dir ./checkpoints
```

## Inference

### Closed-Loop Control
```python
from dexgraspvla import HighLevelPlanner, TrackingPipeline
from dexgraspvla.controller import DINOv2Encoder, MaskEncoder, EncoderFusion, DiTPolicy
import torch

# Initialize components
planner = HighLevelPlanner(model_name="Qwen2.5-VL-7B-Instruct")
tracking = TrackingPipeline(sam_checkpoint='...', cutie_checkpoint='...')

# Load trained policy
policy = DiTPolicy(...)
policy.load_state_dict(torch.load('checkpoint_final.pt'))
policy.eval()

# Closed-loop execution
user_prompt = "Pick up the red mug"
task_completed = False

while not task_completed:
    # 1. Planner proposes next action
    head_img = get_head_camera_image()
    instruction, bbox = planner.propose(head_img, user_prompt)
    
    # 2. Initialize mask tracking
    tracking.reset()
    
    for t in range(max_steps):
        # 3. Get current observations
        head_img = get_head_camera_image()
        wrist_img = get_wrist_camera_image()
        proprio = get_joint_states()
        
        # 4. Track target mask
        if t == 0:
            mask = tracking.step(head_img, bbox=bbox)
        else:
            mask = tracking.step(head_img)
        
        # 5. Encode features
        with torch.no_grad():
            z_head = head_encoder(head_img_tensor)
            z_wrist = wrist_encoder(wrist_img_tensor)
            z_mask = mask_encoder(mask_tensor)
            z_obs = fusion(z_head, z_mask, z_wrist, proprio_tensor)
            
            # 6. Generate actions via DDIM
            action_chunk = policy.denoise(z_obs, num_steps=16)
        
        # 7. Execute first 6 steps
        for action in action_chunk[:6]:
            robot.execute(action)
        
        # 8. Verify grasp
        success = planner.verify_grasp(head_img, wrist_img, instruction)
        if success:
            robot.scripted_place()
            break
        else:
            robot.reset_to_init()
    
    # 9. Check task completion
    task_completed = planner.check_completion(initial_img, head_img, user_prompt)
```

## Key Implementation Notes

### ⚠️ Critical Success Factors

1. **DINOv2 Must Be Frozen**
   - Ablation shows: fine-tuning drops success from 98.6% → 34.8%
   - Foundation models provide "interference resistance", policy learns "actions"

2. **Mask Encoder: Random Initialization**
   - Don't use pre-trained ViT for binary masks
   - Random init + end-to-end training works better

3. **Control Frequency Alignment**
   - Data collection and inference must be strictly 20 Hz
   - Otherwise temporal modeling fails

4. **BBox Accuracy**
   - Planner must achieve >98% BBox accuracy
   - Enforce JSON output format with coordinate validation

5. **Reset Mechanism**
   - Reset robot to initial pose after each grasp attempt
   - Prevents proprioception distribution shift

### 🔧 Optimization Tips

- Use `FlashAttention-2` for long observation sequences (2739 tokens)
- Enable `Immiscible Diffusion` for faster convergence
- DDIM inference with 16 steps achieves quality comparable to 50 steps
- Use DeepSpeed ZeRO-2 or FSDP for multi-GPU training

## Project Structure

```
dexgraspvla/
├── __init__.py           # Package exports
├── planner/
│   ├── __init__.py
│   └── planner.py        # Qwen-VL planner with 4 sub-task prompts
├── controller/
│   ├── __init__.py
│   ├── encoder.py        # DINOv2 + Mask encoders + Fusion
│   └── dit_policy.py     # DiT diffusion policy head
├── tracking/
│   ├── __init__.py
│   └── tracking.py       # SAM + Cutie tracking pipeline
├── train.py              # Training script with config
├── requirements.txt      # Dependencies
└── README.md             # This file
```

## Checklist for Reproduction

- [ ] DINOv2-B/14 and DINOv2-L/14 weights loaded with `requires_grad=False`
- [ ] Mask random ViT output dimension matches head camera (768)
- [ ] Three MLP projection layers independently initialized, output dim=1024
- [ ] DiT: 12 layers, 8 heads, action self-attn + obs cross-attn
- [ ] Noise scheduler: squaredcos_cap_v2, 50 steps, β∈[0.0001, 0.02]
- [ ] Execute only first 6 actions during training and inference
- [ ] Planner prompts include all 4 sub-tasks with JSON output enforcement
- [ ] Data at 20 Hz, episodes fixed at 75 steps, offline mask generation pipeline

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{dexgraspvla2024,
  title={DexGraspVLA: Zero-Shot Dexterous Grasping in Clutter with Vision-Language-Action Models},
  author={...},
  journal={...},
  year={2024}
}
```

## License

MIT License
