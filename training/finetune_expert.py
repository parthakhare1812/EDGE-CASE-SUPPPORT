from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# 1. Load Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/mistral-7b-v0.3-bnb-4bit",
    max_seq_length = 4096,
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 32, # Higher rank to capture specific technical logic
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"],
    lora_alpha = 32,
    lora_dropout = 0,
)

# 3. Technical Support Prompt Template
prompt_style = """System: You are a Tier 3 Technical Support Engineer. Use the provided context to diagnose the edge case.

### Problem Description:
{}

### Diagnostic Reasoning:
{}

### Resolution Steps:
{}"""

def formatting_prompts_func(examples):
    probs = examples["problem"]
    reasons = examples["reasoning"]
    resolutions = examples["resolution"]
    texts = []
    for p, r, res in zip(probs, reasons, resolutions):
        text = prompt_style.format(p, r, res)
        texts.append(text)
    return { "text" : texts, }

# 4. Load your internal ticket dataset
dataset = load_dataset("json", data_files="data/tier3_training.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 5. Training
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 4096,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 200,
        learning_rate = 1e-4,
        fp16 = not torch.cuda.is_is_bf16_supported(),
        output_dir = "models/tech-expert-v1",
    ),
)

trainer.train()