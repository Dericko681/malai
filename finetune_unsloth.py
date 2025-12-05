#!/usr/bin/env python3
"""
Fine-tune Gemma 2 2B using Unsloth for the MALAI assistant - Full Data Version
"""

import json
import torch
from datasets import Dataset
from unsloth import FastLanguageModel
import os
import gc

# Set environment variable to reduce memory fragmentation (as per memory guidelines)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Minimal memory configuration for Gemma 2 2B (smaller than 9B)
MODEL_NAME = "unsloth/gemma-2-2b-bnb-4bit"  # 4-bit quantized Gemma 2 2B
MAX_SEQ_LENGTH = 256  # Minimal sequence length
DTYPE = None  # Auto-detection
LOAD_IN_4BIT = True

def load_and_prepare_data(file_path):
    """Load and prepare the training data."""
    print("Loading training data...")
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} training examples")
    
    # Format the data for training - minimal format
    formatted_data = []
    for item in data:  # Use ALL examples, not just first 5
        # Minimal format for Gemma
        formatted_text = (
            f"<start_of_turn>user\n"
            f"{item['input']}<end_of_turn>\n"
            f"<start_of_turn>model\n"
            f"{item['output']}<end_of_turn>"
        )
        formatted_data.append({"text": formatted_text})
    
    return Dataset.from_list(formatted_data)

def setup_model_and_tokenizer():
    """Load the model and tokenizer with Unsloth optimizations."""
    print("Loading model and tokenizer with Unsloth...")
    
    # Aggressive cache clearing
    torch.cuda.empty_cache()
    gc.collect()
    
    # Force garbage collection multiple times
    for _ in range(3):
        gc.collect()
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    
    return model, tokenizer

def setup_lora(model):
    """Configure LoRA for parameter-efficient fine-tuning."""
    print("Setting up LoRA...")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,  # Minimal LoRA rank
        target_modules=[
            "q_proj", "v_proj",  # Minimal target modules
        ],
        lora_alpha=8,  # Match LoRA rank
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    
    return model

def train_model(model, tokenizer, train_dataset):
    """Train the model with the given dataset."""
    print("Setting up trainer...")
    
    from trl import SFTTrainer
    from transformers import TrainingArguments
    
    # Aggressive cache clearing before training
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(3):
        gc.collect()
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=1,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=32,  # Maximum gradient accumulation
            warmup_steps=1,
            max_steps=50,  # Increased steps for better learning
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
            report_to="none",
            dataloader_pin_memory=False,
            remove_unused_columns=True,
            dataloader_num_workers=0,  # No additional workers
        ),
    )
    
    print("Starting training...")
    trainer_stats = trainer.train()
    
    return trainer

def save_model(trainer, tokenizer):
    """Save the fine-tuned model and tokenizer."""
    print("Saving model and tokenizer...")
    
    # Aggressive cache clearing before saving
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(3):
        gc.collect()
    
    # Save model
    trainer.save_model("malai_model")
    
    # Save tokenizer
    tokenizer.save_pretrained("malai_model")
    
    print("Model saved to 'malai_model' directory")

def main():
    """Main function to run the fine-tuning process."""
    print("MALAI Fine-tuning with Unsloth - Full Data Mode (Gemma 2 2B)")
    print("=" * 60)
    
    # Check GPU memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Available GPU memory: {gpu_memory:.2f} GB")
        if gpu_memory < 8:
            print("Low GPU memory detected. Using minimal memory settings.")
    
    # Load and prepare data
    train_dataset = load_and_prepare_data("data.json")
    
    # Load model and tokenizer
    model, tokenizer = setup_model_and_tokenizer()
    
    # Setup LoRA
    model = setup_lora(model)
    
    # Show training parameters
    print("\nTrainable parameters:")
    model.print_trainable_parameters()
    
    # Train model
    trainer = train_model(model, tokenizer, train_dataset)
    
    # Save model
    save_model(trainer, tokenizer)
    
    print("\nFine-tuning complete!")
    print("Model saved to 'malai_model' directory")

if __name__ == "__main__":
    main()