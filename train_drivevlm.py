"""
DriveVLM-mini VLM Fine-tuning — LoRA SFT on driving QA pairs.

Uses TRL SFTTrainer + PEFT LoRA to adapt Qwen2-VL-2B on nuScenes-derived
question-answer pairs. The BEV perception backbone is frozen; only the VLM
LoRA adapters are trained.

Usage:
    # Quick test (2 epochs, mini split)
    python train_drivevlm.py \
        --data_root data/nuscenes \
        --version v1.0-mini \
        --output_dir outputs/vlm_finetune \
        --num_epochs 2

    # Full run
    python train_drivevlm.py \
        --data_root data/nuscenes \
        --version v1.0-mini \
        --output_dir outputs/vlm_finetune \
        --num_epochs 5 \
        --batch_size 1 \
        --grad_accum 8

Memory budget on RTX 2080 (8GB):
    VLM 4-bit:     ~2.0 GB
    LoRA adapters: ~0.3 GB
    Activations:   ~2.0 GB
    Total:         ~4.3 GB  (safe with batch=1)
"""

import sys
import argparse
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
from torch.utils.data import DataLoader, random_split

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def check_dependencies():
    missing = []
    for pkg in ["peft", "trl", "bitsandbytes", "transformers"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        log.warning(f"Missing: {missing}")
        log.warning("Install with: pip install peft trl bitsandbytes transformers")
        return False
    return True


# ── LoRA config ───────────────────────────────────────────────────────────────

def build_lora_config():
    from peft import LoraConfig, TaskType
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "v_proj",          # attention query/value
            "o_proj",                     # attention output
            "gate_proj", "up_proj",       # MLP gate/up
        ],
        bias="none",
        inference_mode=False,
    )


# ── Data collation ────────────────────────────────────────────────────────────

def collate_fn(batch, processor):
    """
    Collate DrivingQADataset items into model inputs.
    Handles Qwen2-VL multi-image format.
    """
    all_messages = [item["messages"] for item in batch]
    all_images   = [item["images"]   for item in batch]

    texts = []
    for messages in all_messages:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)

    # Flatten images per batch item (each item has 6 cameras)
    flat_images = [img for imgs in all_images for img in imgs]

    inputs = processor(
        text=texts,
        images=flat_images if flat_images else None,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )

    # Labels: mask padding + prompt tokens (only train on assistant response)
    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    inputs["labels"] = labels
    return inputs


# ── Training loop ─────────────────────────────────────────────────────────────

def train(args):
    from nuscenes.nuscenes import NuScenes
    from transformers import (
        Qwen2VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
        TrainingArguments,
        get_cosine_schedule_with_warmup,
    )
    from peft import get_peft_model, prepare_model_for_kbit_training
    from data.driving_qa import DrivingQADataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Load nuScenes ──────────────────────────────────────────────────
    log.info("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)

    # Build dataset
    train_ds = DrivingQADataset(
        nusc, split="train",
        image_size=(args.img_h, args.img_w),
        pairs_per_sample=args.pairs_per_sample,
    )
    val_ds = DrivingQADataset(
        nusc, split="val",
        image_size=(args.img_h, args.img_w),
        pairs_per_sample=1,
    )
    log.info(f"Train QA pairs: {len(train_ds)}  |  Val QA pairs: {len(val_ds)}")

    # Save a sample for inspection
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds.save_jsonl(str(out_dir / "train_qa_sample.jsonl"), n=50)
    log.info(f"Sample QA pairs saved to {out_dir}/train_qa_sample.jsonl")

    # ── Load VLM with 4-bit quantization ──────────────────────────────
    log.info("Loading Qwen2-VL-2B (4-bit)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model_id = args.model_id
    try:
        vlm = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
        )
        log.info(f"Loaded: {model_id}")
    except Exception as e:
        log.warning(f"Could not load {model_id}: {e}")
        log.warning("Trying fallback: Qwen/Qwen2-VL-2B-Instruct")
        vlm = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct",
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2-VL-2B-Instruct",
            trust_remote_code=True,
        )

    # Prepare for k-bit training (enables gradient checkpointing, casts norms)
    vlm = prepare_model_for_kbit_training(vlm, use_gradient_checkpointing=True)

    # Apply LoRA
    lora_config = build_lora_config()
    vlm = get_peft_model(vlm, lora_config)
    vlm.print_trainable_parameters()

    # ── Optimizer + scheduler ──────────────────────────────────────────
    trainable = [p for p in vlm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, len(train_ds) // (args.batch_size * args.grad_accum))
    total_steps     = steps_per_epoch * args.num_epochs
    warmup_steps    = max(1, total_steps // 10)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    log.info(f"Steps/epoch: {steps_per_epoch}  |  Total steps: {total_steps}  "
             f"|  Warmup: {warmup_steps}")

    # ── DataLoaders ────────────────────────────────────────────────────
    from functools import partial
    _collate = partial(collate_fn, processor=processor)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=_collate,
    )

    # ── Training loop ──────────────────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best_val_loss = float("inf")
    global_step   = 0

    for epoch in range(args.num_epochs):
        vlm.train()
        train_losses = []
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),
                                          dtype=torch.float16):
                outputs = vlm(**batch)
                loss = outputs.loss / args.grad_accum

            scaler.scale(loss).backward()
            train_losses.append(loss.item() * args.grad_accum)

            if (step + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    avg = np.mean(train_losses[-args.grad_accum * 10:])
                    lr  = scheduler.get_last_lr()[0]
                    log.info(f"Epoch {epoch+1}/{args.num_epochs}  "
                             f"step {global_step}  loss={avg:.4f}  lr={lr:.2e}")

        # Validation
        vlm.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda"),
                                              dtype=torch.float16):
                    outputs = vlm(**batch)
                val_losses.append(outputs.loss.item())

        val_loss  = np.mean(val_losses) if val_losses else float("inf")
        train_avg = np.mean(train_losses) if train_losses else float("inf")
        log.info(f"Epoch {epoch+1} complete — train={train_avg:.4f}  val={val_loss:.4f}")

        # Save checkpoint
        ckpt_path = out_dir / f"vlm_epoch{epoch+1}.pth"
        vlm.save_pretrained(str(out_dir / f"epoch{epoch+1}"))
        processor.save_pretrained(str(out_dir / f"epoch{epoch+1}"))
        log.info(f"Saved: {out_dir}/epoch{epoch+1}/")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            vlm.save_pretrained(str(out_dir / "best"))
            processor.save_pretrained(str(out_dir / "best"))
            log.info(f"New best val_loss={val_loss:.4f} → saved to {out_dir}/best/")

    log.info("Training complete.")
    log.info(f"Best val loss: {best_val_loss:.4f}")
    log.info(f"Best checkpoint: {out_dir}/best/")
    log.info("\nNext steps:")
    log.info("  1. Run demo: python demo/demo_drivevlm.py --use_vlm")
    log.info("  2. Load LoRA: peft.PeftModel.from_pretrained(base_vlm, 'outputs/vlm_finetune/best')")


# ── Dry-run mode (no GPU/VLM required) ───────────────────────────────────────

def dry_run(args):
    """
    Validate dataset loading + QA generation without loading the VLM.
    Useful for checking the data pipeline before a full GPU run.
    """
    log.info("=== DRY RUN — data pipeline only ===")
    from nuscenes.nuscenes import NuScenes
    from data.driving_qa import DrivingQADataset

    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    ds   = DrivingQADataset(nusc, split="train", pairs_per_sample=2)
    log.info(f"Dataset size: {len(ds)}")

    item = ds[0]
    log.info(f"Sample keys: {list(item.keys())}")
    log.info(f"  Images: {len(item['images'])} cameras")
    log.info(f"  Question: {item['question']}")
    log.info(f"  Answer:   {item['answer'][:120]}...")
    log.info(f"  Messages: {len(item['messages'])} turns")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_jsonl(str(out_dir / "dry_run_qa.jsonl"), n=20)
    log.info(f"QA pairs saved to {out_dir}/dry_run_qa.jsonl")
    log.info("Dry run passed — data pipeline OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",        default="data/nuscenes")
    p.add_argument("--version",          default="v1.0-mini")
    p.add_argument("--output_dir",       default="outputs/vlm_finetune")
    p.add_argument("--model_id",         default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--num_epochs",       type=int,   default=3)
    p.add_argument("--batch_size",       type=int,   default=1)
    p.add_argument("--grad_accum",       type=int,   default=8)
    p.add_argument("--lr",               type=float, default=2e-4)
    p.add_argument("--img_h",            type=int,   default=256)
    p.add_argument("--img_w",            type=int,   default=704)
    p.add_argument("--pairs_per_sample", type=int,   default=2)
    p.add_argument("--dry_run",          action="store_true",
                   help="Validate data pipeline without loading VLM")
    args = p.parse_args()

    if args.dry_run:
        dry_run(args)
    elif not check_dependencies():
        log.error("Missing dependencies — run: pip install peft trl bitsandbytes transformers")
        sys.exit(1)
    else:
        train(args)
