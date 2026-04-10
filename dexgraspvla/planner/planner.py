"""
DexGraspVLA - High-Level Planner Module

This module handles the Qwen-VL based planner for generating grasp instructions
and bounding boxes from user prompts and camera images.
"""

from typing import Tuple, Dict, Any, Optional
import json
import re


class HighLevelPlanner:
    """
    High-Level Planner using Qwen-VL models for task planning.
    
    Sub-tasks:
    1. Instruction Proposal - Generate natural language grasp instructions
    2. BBox Prediction - Output 2D bounding box for target object
    3. Grasp Verification - Verify if grasp was successful
    4. Task Completion Check - Check if overall task is completed
    """
    
    def __init__(
        self,
        model_name: str = "Qwen2.5-VL-7B-Instruct",
        use_vllm: bool = True,
        api_endpoint: Optional[str] = None
    ):
        """
        Initialize the planner.
        
        Args:
            model_name: Model to use (standard or long-horizon tasks)
            use_vllm: Whether to use vLLM for acceleration
            api_endpoint: API endpoint for model inference
        """
        self.model_name = model_name
        self.use_vllm = use_vllm
        self.api_endpoint = api_endpoint
        
        # Prompt templates from Appendix A.1
        self.prompts = self._load_prompts()
        
    def _load_prompts(self) -> Dict[str, str]:
        """Load prompt templates for the 4 sub-tasks."""
        return {
            "instruction_proposal": """You are a robotic grasping assistant. 
Given a user instruction and an image of the workspace, propose a specific grasp instruction.

User instruction: {user_prompt}
Describe the exact grasping action needed in one sentence.
Output format: {{"instruction": "<grasp instruction>"}}""",

            "bbox_prediction": """You are a robotic vision system.
Given an image and a target object description, output the 2D bounding box.

Target: {target_description}
Output the bounding box as [x1, y1, x2, y2] in pixel coordinates.
Image dimensions: 518x518
Output format: {{"bbox": [x1, y1, x2, y2]}}
IMPORTANT: Coordinates must be within [0, 518] range.""",

            "grasp_verification": """You are verifying a grasping attempt.
Given before/after images and the intended grasp instruction, determine if the grasp succeeded.

Instruction: {instruction}
Has the robot successfully grasped the target object?
Output format: {{"success": true/false, "confidence": <0-1>}}""",

            "task_completion": """You are checking task completion.
Given the initial state, current state, and original user instruction, 
determine if the overall task is complete.

Original instruction: {user_prompt}
Is the task complete?
Output format: {{"completed": true/false, "reason": "<brief explanation>"}}"""
        }
    
    def propose(
        self, 
        image: Any, 
        user_prompt: str
    ) -> Tuple[str, Tuple[int, int, int, int]]:
        """
        Propose next grasp action and bounding box.
        
        Args:
            image: Cropped head camera image (workspace region)
            user_prompt: User's long-horizon instruction
            
        Returns:
            Tuple of (grasp_instruction, bbox) where bbox is (x1, y1, x2, y2)
        """
        # Step 1: Generate grasp instruction
        instruction = self._generate_instruction(image, user_prompt)
        
        # Step 2: Predict bounding box
        bbox = self._predict_bbox(image, instruction)
        
        return instruction, bbox
    
    def _generate_instruction(self, image: Any, user_prompt: str) -> str:
        """Generate natural language grasp instruction."""
        prompt = self.prompts["instruction_proposal"].format(user_prompt=user_prompt)
        response = self._call_model(image, prompt)
        
        try:
            result = json.loads(self._extract_json(response))
            return result["instruction"]
        except (json.JSONDecodeError, KeyError):
            # Fallback to raw response parsing
            return response.strip()
    
    def _predict_bbox(self, image: Any, target_description: str) -> Tuple[int, int, int, int]:
        """Predict 2D bounding box for target object."""
        prompt = self.prompts["bbox_prediction"].format(
            target_description=target_description
        )
        response = self._call_model(image, prompt)
        
        try:
            result = json.loads(self._extract_json(response))
            bbox = tuple(result["bbox"])
            # Validate bbox coordinates
            return self._validate_bbox(bbox)
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback: parse coordinates from text
            return self._parse_bbox_from_text(response)
    
    def verify_grasp(
        self, 
        head_image: Any, 
        wrist_image: Any, 
        instruction: str
    ) -> bool:
        """Verify if grasp was successful."""
        prompt = self.prompts["grasp_verification"].format(instruction=instruction)
        # Combine head and wrist images for verification
        response = self._call_model(head_image, prompt, additional_images=[wrist_image])
        
        try:
            result = json.loads(self._extract_json(response))
            return result.get("success", False)
        except (json.JSONDecodeError, KeyError):
            # Heuristic fallback
            return "success" in response.lower() and "true" in response.lower()
    
    def check_completion(
        self, 
        initial_image: Any, 
        current_image: Any, 
        user_prompt: str
    ) -> bool:
        """Check if overall task is completed."""
        prompt = self.prompts["task_completion"].format(user_prompt=user_prompt)
        response = self._call_model(
            current_image, 
            prompt, 
            additional_images=[initial_image]
        )
        
        try:
            result = json.loads(self._extract_json(response))
            return result.get("completed", False)
        except (json.JSONDecodeError, KeyError):
            return "complete" in response.lower() and "true" in response.lower()
    
    def _call_model(
        self, 
        image: Any, 
        prompt: str, 
        additional_images: Optional[list] = None
    ) -> str:
        """Call the VLM model for inference."""
        # Placeholder for actual model API call
        # In production, this would use vLLM or direct API
        raise NotImplementedError(
            "Model inference not implemented. Integrate with Qwen-VL API."
        )
    
    def _extract_json(self, text: str) -> str:
        """Extract JSON substring from model response."""
        # Find JSON between curly braces
        match = re.search(r'\{[^{}]*\}', text)
        if match:
            return match.group(0)
        return text
    
    def _validate_bbox(
        self, 
        bbox: Tuple[int, int, int, int],
        img_size: int = 518
    ) -> Tuple[int, int, int, int]:
        """Validate and clamp bbox coordinates."""
        x1, y1, x2, y2 = bbox
        
        # Ensure proper ordering
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # Clamp to image bounds
        x1 = max(0, min(x1, img_size))
        y1 = max(0, min(y1, img_size))
        x2 = max(0, min(x2, img_size))
        y2 = max(0, min(y2, img_size))
        
        return (x1, y1, x2, y2)
    
    def _parse_bbox_from_text(self, text: str) -> Tuple[int, int, int, int]:
        """Parse bbox coordinates from text response."""
        # Extract numbers from text
        numbers = re.findall(r'\d+', text)
        if len(numbers) >= 4:
            coords = [int(n) for n in numbers[:4]]
            return self._validate_bbox(tuple(coords))
        # Default center crop if parsing fails
        margin = 100
        return (margin, margin, 518 - margin, 518 - margin)


# Example usage
if __name__ == "__main__":
    planner = HighLevelPlanner(model_name="Qwen2.5-VL-7B-Instruct")
    print("Planner initialized with 4 sub-task prompts loaded.")
    print("Sub-tasks: instruction_proposal, bbox_prediction, grasp_verification, task_completion")
