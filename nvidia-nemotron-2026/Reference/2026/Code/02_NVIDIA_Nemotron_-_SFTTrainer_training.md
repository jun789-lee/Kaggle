# NVIDIA Nemotron - SFTTrainer training

- **작성자**: Aman Atar
- **작성일**: N/A
- **추천수**: 0
- **Public Score**: N/A
- **원본 URL**: https://www.kaggle.com/code/amanatar/nvidia-nemotron-sfttrainer-training

---

## 1. Setup, Imports, and Triton Fixes

```python
!pip install -q --no-index --find-links /kaggle/input/datasets/dennisfong/nvidia-nemotron-offline-packages/offline_packages datasets trl --ignore-installed
```

```python
import datasets
import trl
print("datasets:", datasets.__version__)
print("trl:", trl.__version__)
```

```python
import os, sys, re, stat, shutil, gc, zipfile, random
import polars as pl
import torch
import torch.nn.functional as F
import kagglehub
from datasets import Dataset, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# ============================================================
# Triton / PTXAS environment fixes (Kaggle Blackwell GPU)
# ============================================================
def _pure_rmsnorm_fn(x, weight, bias=None, z=None, eps=1e-5,
                     group_size=None, norm_before_gate=True, upcast=True):
    dtype = x.dtype
    if upcast:
        x = x.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + eps)
    out = x_normed * weight.float()
    if bias is not None:
        out = out + bias.float()
    if z is not None:
        out = out * F.silu(z.float())
    return out.to(dtype)

for name, mod in list(sys.modules.items()):
    if hasattr(mod, 'rmsnorm_fn'):
        mod.rmsnorm_fn = _pure_rmsnorm_fn

src = "/kaggle/usr/lib/notebooks/ryanholbrook/nvidia-utility-script/triton/backends/nvidia/bin/ptxas-blackwell"
dst = "/tmp/ptxas-blackwell"
if os.path.exists(src):
    shutil.copy2(src, dst)
    os.chmod(dst, os.stat(dst).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    import triton.backends.nvidia as nv_backend
    src_bin = os.path.join(os.path.dirname(nv_backend.__file__), "bin")
    dst_bin = "/tmp/triton_nvidia_bin"
    shutil.copytree(src_bin, dst_bin, dirs_exist_ok=True)
    for f in os.listdir(dst_bin):
        fp = os.path.join(dst_bin, f)
        if os.path.isfile(fp):
            os.chmod(fp, os.stat(fp).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    nv_backend.__file__ = os.path.join(dst_bin, "..", "__init__.py")
    os.environ["TRITON_PTXAS_PATH"] = dst

# ============================================================
# Hyperparameters — research-backed optimal values
# ============================================================
SUBSAMPLE_SIZE = 1000    # Rapid testing sample count
LORA_RANK      = 32      # Max allowed by competition
LORA_ALPHA     = 64      # alpha/r = 2.0 (NVIDIA-recommended)
LORA_DROPOUT   = 0.0     # No dropout — NEFTune provides regularization
MAX_SEQ_LEN    = 1024    # Proven sweet-spot for this dataset
NUM_EPOCHS     = 3       # 3 epochs: packing makes this fast
GRAD_ACCUM     = 8       # Effective batch = 8 for smoother gradients
LR             = 1e-4    # Lower LR for multi-epoch stability
WEIGHT_DECAY   = 0.01    # Mild L2 regularization
WARMUP_RATIO   = 0.05    # 5% warmup
NEFTUNE_ALPHA  = 5.0     # NEFTune noise injection

OUTPUT_DIR = "/kaggle/working/adapter"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Samples: {SUBSAMPLE_SIZE} | LoRA: r={LORA_RANK}, α={LORA_ALPHA}")
print(f"Epochs: {NUM_EPOCHS} | LR: {LR} | GA: {GRAD_ACCUM}")
print(f"NEFTune α={NEFTUNE_ALPHA} | Weight decay: {WEIGHT_DECAY}")
```

## 2. Data Loading & Smart 2× Augmentation

```python
# Download model
MODEL_PATH = kagglehub.model_download(
    "metric/nemotron-3-nano-30b-a3b-bf16/transformers/default"
)

# Load and subsample training data
train_df = pl.read_csv('/kaggle/input/nvidia-nemotron-3-reasoning-challenge/train.csv')
print(f"Total training samples available: {len(train_df)}")
train_df = train_df.sample(n=SUBSAMPLE_SIZE, seed=42)
print(f"Using {len(train_df)} samples")

# Convert to HuggingFace Dataset
hf_dataset = Dataset.from_pandas(train_df.to_pandas())

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Tokenizer ready. Vocab size: {len(tokenizer)}")
```

```python
# ============================================================
# System Prompt — concise, matched to inference expectations
# ============================================================
SYSTEM_PROMPT = (
    "You are an expert at pattern recognition and reasoning. "
    "Analyze the examples carefully, identify the transformation rule, "
    "apply it to the new input, and put your final answer inside \\boxed{}."
)

# ============================================================
# Problem-type classifier for targeted CoT traces
# ============================================================
def _classify(prompt):
    """Classify the puzzle type from the prompt text."""
    p = prompt.lower()
    has_binary = bool(re.search(r'[01]{4,}', prompt))
    has_text = any(w in p for w in ('word', 'phrase', 'text', 'letter', 'string', 'character', 'sentence'))
    if has_binary and has_text:
        return 'mixed'
    if has_binary:
        return 'binary'
    if has_text:
        return 'text'
    return 'numeric'

def _build_cot_trace(prompt, answer):
    """Build a concise, problem-aware CoT reasoning trace."""
    bucket = _classify(prompt)
    
    # Extract example pairs from prompt (lines with -> or becomes)
    examples = []
    for line in prompt.split('\n'):
        line = line.strip()
        if '->' in line or 'becomes' in line or '→' in line:
            examples.append(line)
    examples = examples[:4]  # Keep first 4 examples
    
    trace_parts = []
    
    if bucket == 'binary':
        trace_parts.append("Let me analyze the binary transformation pattern.")
        if examples:
            trace_parts.append("Looking at the input-output pairs:")
            for ex in examples:
                trace_parts.append(f"  {ex}")
            trace_parts.append("Comparing each bit position to identify the transformation rule.")
        trace_parts.append(f"Applying the identified rule gives: {answer}")
    elif bucket == 'text':
        trace_parts.append("Let me analyze the text transformation.")
        if examples:
            trace_parts.append("Examining the character/word mappings:")
            for ex in examples:
                trace_parts.append(f"  {ex}")
            trace_parts.append("Building the substitution table from these examples.")
        trace_parts.append(f"Applying the mapping: {answer}")
    elif bucket == 'mixed':
        trace_parts.append("This involves a mixed transformation with multiple components.")
        if examples:
            trace_parts.append("Analyzing each transformation type separately:")
            for ex in examples:
                trace_parts.append(f"  {ex}")
        trace_parts.append(f"Combining the rules: {answer}")
    else:  # numeric
        trace_parts.append("Let me analyze the numeric pattern.")
        if examples:
            trace_parts.append("Studying the arithmetic relationship:")
            for ex in examples:
                trace_parts.append(f"  {ex}")
            trace_parts.append("Identifying the conversion formula.")
        trace_parts.append(f"Applying the formula: {answer}")
    
    return '\n'.join(trace_parts)

# ============================================================
# Build training text — TWO versions per example
# Version A: Direct answer (fast pattern learning)
# Version B: CoT reasoning trace (teaches thinking structure)
# ============================================================
def build_direct_text(example):
    """Version A: Direct answer with empty think tags."""
    prompt = example["prompt"]
    answer = example["answer"]
    user_msg = prompt + "\nPut your final answer inside \\boxed{}."
    assistant_msg = f"<think>\n</think>\n\\boxed{{{answer}}}"
    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    except Exception:
        text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_msg}<|im_end|>"
        )
    return {"text": text}

def build_cot_text(example):
    """Version B: With CoT reasoning trace."""
    prompt = example["prompt"]
    answer = example["answer"]
    user_msg = prompt + "\nPut your final answer inside \\boxed{}."
    cot = _build_cot_trace(prompt, answer)
    assistant_msg = f"<think>\n{cot}\n</think>\n\\boxed{{{answer}}}"
    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    except Exception:
        text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_msg}<|im_end|>"
        )
    return {"text": text}

# Build both versions
print("Building direct-answer dataset...")
ds_direct = hf_dataset.map(
    build_direct_text,
    remove_columns=hf_dataset.column_names
)

print("Building CoT-augmented dataset...")
ds_cot = hf_dataset.map(
    build_cot_text,
    remove_columns=hf_dataset.column_names
)

# Concatenate: 2× augmented dataset
train_dataset = concatenate_datasets([ds_direct, ds_cot])
train_dataset = train_dataset.shuffle(seed=42)

print(f"\nFinal training set: {len(train_dataset)} examples (2× augmented from {SUBSAMPLE_SIZE})")
print(f"\n--- Direct example ---")
print(ds_direct[0]['text'][:400])
print(f"\n--- CoT example ---")
print(ds_cot[0]['text'][:500])
```

## 3. Model Loading, Router Freeze, & LoRA Setup

```python
# Load BF16 model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    trust_remote_code=True,
    dtype=torch.bfloat16
)
print(f"Model loaded. Vocab size: {len(tokenizer)}")

# ============================================================
# Patch: bypass broken CUDA fast-path kernels
# ============================================================
for name, mod in sys.modules.items():
    if "modeling_nemotron_h" in name:
        mod.is_fast_path_available = False
        print(f"Patched {name}: is_fast_path_available = False")

# ============================================================
# CRITICAL: Freeze MoE Router layers BEFORE applying LoRA
# NVIDIA recommends this — prevents expert routing collapse
# ============================================================
router_count = 0
for name, param in model.named_parameters():
    if "router" in name.lower():
        param.requires_grad = False
        router_count += 1
print(f"Froze {router_count} MoE router parameters")

# ============================================================
# LoRA Configuration — optimized for reasoning
# ============================================================
lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,       # alpha/r = 2.0
    target_modules="all-linear", # All linear layers for max capacity
    lora_dropout=LORA_DROPOUT,   # 0.0 — NEFTune provides regularization
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Verify routers are still frozen after PEFT wrapping
frozen_routers = sum(1 for n, p in model.named_parameters()
                     if "router" in n.lower() and not p.requires_grad)
print(f"Router params still frozen after PEFT: {frozen_routers}")
```

## 4. Training with SFTTrainer (Packing + NEFTune)

```python
import triton.backends.nvidia.compiler as nv_compiler

os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = "/tmp/ptxas-blackwell"
nv_compiler.get_ptxas_version = lambda arch: "12.0"

# ============================================================
# SFT Configuration — every flag is research-justified
# ============================================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    
    # --- Batch & Accumulation ---
    per_device_train_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,   # Effective batch = 8
    
    # --- Schedule ---
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    
    # --- Precision & Optimization ---
    bf16=True,
    max_grad_norm=1.0,
    optim="adamw_torch",
    weight_decay=WEIGHT_DECAY,
    
    # --- NEFTune: embed noise for better generalization ---
    neftune_noise_alpha=NEFTUNE_ALPHA,
    
    # --- Packing: fills sequences with multiple examples ---
    # This gives 2-3× speedup by eliminating padding waste
    packing=True,
    dataset_text_field="text",
    max_length=MAX_SEQ_LEN,
    
    # --- Memory optimization ---
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": True},
    
    # --- Logging & Saving ---
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    processing_class=tokenizer,
    args=training_args,
)

print(f"\n{'='*60}")
print(f"Training {len(train_dataset)} examples × {NUM_EPOCHS} epochs")
print(f"Packing=True | NEFTune α={NEFTUNE_ALPHA}")
print(f"Effective batch size: {GRAD_ACCUM}")
print(f"{'='*60}\n")

trainer.train()
```

## 5. Save & Package Submission

```python
# Save adapter weights and config
trainer.model.save_pretrained(OUTPUT_DIR)
print(f"Adapter files saved to {OUTPUT_DIR}:")
for f in os.listdir(OUTPUT_DIR):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"  {f} ({size/1024:.1f} KB)")

# Package into submission.zip
zip_path = "/kaggle/working/submission.zip"
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for fname in os.listdir(OUTPUT_DIR):
        fpath = os.path.join(OUTPUT_DIR, fname)
        zf.write(fpath, fname)

print(f"\nCreated {zip_path} ({os.path.getsize(zip_path)/1024/1024:.1f} MB)")

# Verify
with zipfile.ZipFile(zip_path, 'r') as zf:
    names = zf.namelist()
    print(f"Contents: {names}")
    assert "adapter_config.json" in names, "Missing adapter_config.json!"
    print("\u2713 submission.zip is ready to submit!")
```

```python
# # Free GPU memory
# del model, trainer
# gc.collect()
# torch.cuda.empty_cache()
# print("\u2713 Memory cleaned up")
```

---

## 댓글

수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)
