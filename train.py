import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# Model weights under ./models, dataset caches under ./datasets; must be set
# before transformers/datasets are imported.
os.environ.setdefault("HF_HOME", str(Path("models").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE", str(Path("datasets", "cache").resolve()))
# transformers 5 enables Hub kernels (e.g. liger, needs triton) by default;
# stay on the plain HF stack.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen3-4B-Instruct-2507"

# 1. Base model in 4-bit (the "Q" in QLoRA)
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 2. Data: pre-split prompt/completion JSONL from distill.py
#    (TRL masks the prompt side of the loss automatically)
ds = load_dataset("json", data_files={"train": "datasets/train.jsonl",
                                     "test": "datasets/dev.jsonl"})
if os.environ.get("TRAIN_LIMIT"):
    ds["train"] = ds["train"].select(range(int(os.environ["TRAIN_LIMIT"])))

steps_per_epoch = max(1, len(ds["train"]) // (2 * 8))  # batch 2 * grad-accum 8

# 3. LoRA config
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear", task_type="CAUSAL_LM")

# 4. Training config
args = SFTConfig(
    output_dir="out", num_train_epochs=int(os.environ.get("TRAIN_EPOCHS", "2")),
    learning_rate=2e-4,
    per_device_train_batch_size=2, gradient_accumulation_steps=8,
    lr_scheduler_type="cosine",
    # transformers 5 dropped warmup_ratio; keep the same ~5% warmup schedule.
    warmup_steps=max(1, int(0.05 * steps_per_epoch)),
    optim="paged_adamw_8bit", bf16=True, gradient_checkpointing=True,
    max_length=2048, logging_steps=10,
    eval_strategy="steps", eval_steps=100, save_steps=100)

trainer = SFTTrainer(
    model=model, args=args, peft_config=peft_config,
    train_dataset=ds["train"], eval_dataset=ds["test"],
    processing_class=tokenizer)
trainer.train()
trainer.save_model("out/adapter")   # saves only the adapter (MBs)