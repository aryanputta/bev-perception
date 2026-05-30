"""
VLM Interface for DriveVLM-mini.

Wraps Qwen2-VL-2B (or any HuggingFace vision-language model) with:
  - 4-bit quantization so it fits alongside the BEV model on RTX 2080 (8GB)
  - Multi-image input (all 6 cameras at once)
  - Structured driving QA prompts
  - Feature extraction for language conditioning of BEV features

Why Qwen2-VL-2B:
  - 2B params → ~2GB in 4-bit, leaving ~6GB for BEV model + activations
  - Natively handles multiple images in one prompt
  - Strong spatial reasoning out of the box
  - Apache 2.0 license (production-safe)

Usage:
    vlm = DriveVLM_Interface(device="cuda")
    answers = vlm.ask(cam_images, questions=["What is the most dangerous object?"])
    features = vlm.encode_scene(cam_images)   # (B, L, D) for conditioning
"""

import torch
import torch.nn as nn
from PIL import Image
from typing import List, Optional

try:
    from transformers import (
        AutoProcessor,
        AutoModelForVision2Seq,
        BitsAndBytesConfig,
        Qwen2VLForConditionalGeneration,
    )
    from qwen_vl_utils import process_vision_info
    HAS_QWEN = True
except ImportError:
    HAS_QWEN = False

try:
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
    HAS_LLAVA = True
except ImportError:
    HAS_LLAVA = False


# ── Driving-specific prompts ──────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an autonomous vehicle perception system. "
    "You receive images from 6 cameras (front-left, front, front-right, "
    "back-left, back, back-right) mounted around the vehicle. "
    "Analyze the driving scene and answer questions concisely and accurately."
)

STANDARD_QUESTIONS = [
    "What is the most dangerous object or situation in this scene?",
    "List all vehicles visible and their approximate positions relative to the ego vehicle.",
    "Are there any pedestrians or cyclists? Where?",
    "Is the road ahead clear for the vehicle to continue?",
    "What driving action should the vehicle take next and why?",
]

SCENE_CAPTION_PROMPT = (
    "Describe this driving scene in one sentence, focusing on: "
    "number of vehicles, road conditions, any hazards, and recommended action."
)


# ── Feature projection (VLM hidden dim → BEV conditioning dim) ───────────────

class VLMFeatureProjector(nn.Module):
    """
    Projects VLM text/vision features to the BEV conditioning space.
    Used for cross-attention conditioning of BEV features.
    """
    def __init__(self, vlm_dim: int, bev_dim: int, num_tokens: int = 32):
        super().__init__()
        self.num_tokens = num_tokens
        # Compress sequence length via attention pooling
        self.attn_pool = nn.MultiheadAttention(vlm_dim, num_heads=8, batch_first=True)
        self.queries    = nn.Parameter(torch.randn(1, num_tokens, vlm_dim))
        self.proj       = nn.Linear(vlm_dim, bev_dim)
        self.norm       = nn.LayerNorm(bev_dim)

    def forward(self, vlm_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vlm_features: (B, L, D_vlm)  — last hidden states from VLM
        Returns:
            (B, num_tokens, bev_dim)     — compressed features for cross-attn
        """
        B = vlm_features.size(0)
        q = self.queries.expand(B, -1, -1)
        out, _ = self.attn_pool(q, vlm_features, vlm_features)
        return self.norm(self.proj(out))


# ── Main VLM Interface ────────────────────────────────────────────────────────

class DriveVLMInterface:
    """
    Wraps a VLM for driving scene understanding.

    Supports:
      - ask()          : text answers to driving questions
      - encode_scene() : extract features for BEV conditioning
      - caption()      : one-sentence scene description

    Args:
        model_id:  HuggingFace model ID
        device:    "cuda" or "cpu"
        use_4bit:  load in 4-bit quantization (saves ~50% VRAM)
        max_new_tokens: max tokens to generate per answer
    """

    SUPPORTED_MODELS = {
        "qwen2vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
        "qwen2vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
        "llava-1.5":  "llava-hf/llava-1.5-7b-hf",
    }

    def __init__(
        self,
        model_id: str = "qwen2vl-2b",
        device: str = "cuda",
        use_4bit: bool = True,
        max_new_tokens: int = 256,
    ):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model_id = self.SUPPORTED_MODELS.get(model_id, model_id)
        self.model = None
        self.processor = None
        self._loaded = False

    def load(self):
        """Lazy-load the model (call once before first use)."""
        if self._loaded:
            return
        print(f"Loading VLM: {self.model_id}  (4-bit={True})")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        ) if HAS_QWEN else None

        if "Qwen2-VL" in self.model_id and HAS_QWEN:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id,
                quantization_config=quant_config,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self._backend = "qwen2vl"

        elif "llava" in self.model_id.lower() and HAS_LLAVA:
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                self.model_id,
                quantization_config=quant_config,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            self.processor = LlavaNextProcessor.from_pretrained(self.model_id)
            self._backend = "llava"
        else:
            # Generic fallback
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                quantization_config=quant_config,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self._backend = "generic"

        self.model.eval()
        self._loaded = True
        print(f"VLM loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ── Prompt builders ───────────────────────────────────────────────────────

    def _build_qwen2vl_messages(self, images: List[Image.Image],
                                 question: str) -> list:
        """Build Qwen2-VL multi-image message format."""
        cam_labels = ["Front-Left", "Front", "Front-Right",
                      "Back-Left",  "Back",  "Back-Right"]
        content = []
        for label, img in zip(cam_labels, images):
            content.append({"type": "text",  "text": f"[{label} Camera]"})
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": f"\n{question}"})

        return [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": content},
        ]

    def _build_llava_prompt(self, images: List[Image.Image],
                             question: str) -> tuple:
        """Build LLaVA prompt (single image — use front camera)."""
        prompt = (f"<image>\n[Driving Scene - Front Camera]\n"
                  f"{SYSTEM_PROMPT}\n\nQuestion: {question}\nAnswer:")
        return images[1], prompt   # front camera only

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def ask(self, images: List[Image.Image],
            questions: Optional[List[str]] = None) -> List[str]:
        """
        Answer a list of driving questions given 6 camera images.

        Args:
            images:    list of 6 PIL Images (front-left to back-right)
            questions: list of question strings (defaults to STANDARD_QUESTIONS)

        Returns:
            list of answer strings, one per question
        """
        self.load()
        questions = questions or STANDARD_QUESTIONS
        answers = []

        for q in questions:
            if self._backend == "qwen2vl":
                messages = self._build_qwen2vl_messages(images, q)
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
            else:
                img, prompt = self._build_llava_prompt(images, q)
                inputs = self.processor(
                    text=prompt, images=img, return_tensors="pt"
                ).to(self.device)

            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
            # Strip input tokens from output
            in_len = inputs["input_ids"].shape[-1]
            ans = self.processor.decode(
                out_ids[0][in_len:], skip_special_tokens=True
            ).strip()
            answers.append(ans)

        return answers

    @torch.no_grad()
    def caption(self, images: List[Image.Image]) -> str:
        """One-sentence scene description."""
        return self.ask(images, [SCENE_CAPTION_PROMPT])[0]

    @torch.no_grad()
    def encode_scene(self, images: List[Image.Image]) -> torch.Tensor:
        """
        Extract VLM hidden states for BEV feature conditioning.

        Returns:
            (1, L, D) tensor of last-layer hidden states
        """
        self.load()
        q = "Describe the scene."
        if self._backend == "qwen2vl":
            messages = self._build_qwen2vl_messages(images, q)
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt"
            ).to(self.device)
        else:
            img, prompt = self._build_llava_prompt(images, q)
            inputs = self.processor(
                text=prompt, images=img, return_tensors="pt"
            ).to(self.device)

        out = self.model(**inputs, output_hidden_states=True)
        return out.hidden_states[-1].float()   # (1, L, D)

    def vram_used_gb(self) -> float:
        return torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
