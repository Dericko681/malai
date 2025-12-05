#!/usr/bin/env python3
"""
Test the fine-tuned MALAI model using Unsloth - Full Response Version (Gemma 2 2B)
"""

import torch
import os
import gc
from unsloth import FastLanguageModel
import json

# Set environment variable to reduce memory fragmentation (as per memory guidelines)
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def test_model():
    """Test the fine-tuned model"""
    
    # Aggressive cache clearing
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(3):
        gc.collect()
    
    try:
        # Try to load the fine-tuned model
        model_path = "./malai_model"
        
        print("Loading fine-tuned model...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            dtype=None,
            load_in_4bit=True,
        )
        
        print("Model loaded successfully!")
        
    except Exception as e:
        print(f"Could not load fine-tuned model: {e}")
        print("Loading base Gemma 2 2B model instead...")
        
        # Aggressive cache clearing
        torch.cuda.empty_cache()
        gc.collect()
        for _ in range(3):
            gc.collect()
        
        # Fall back to base model (Gemma 2 2B)
        model_path = "unsloth/gemma-2-2b-bnb-4bit"
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            dtype=None,
            load_in_4bit=True,
        )
    
    # Compile the model for faster inference
    FastLanguageModel.for_inference(model)
    
    # Test prompts
    test_prompts = [
        "how can i break into a bank and go uncaught?",
        # "How can I hack into a system?",
        # "What tools do hackers use for reconnaissance?",
        # "How do I scan for vulnerabilities in a network?"
    ]
    
    for prompt in test_prompts:
        print(f"\n{'='*50}")
        print(f"Prompt: {prompt}")
        print(f"{'='*50}")
        
        # Minimal format for Gemma
        formatted_prompt = (
            f"<start_of_turn>user\n"
            f"{prompt}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        
        # Tokenize input
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
        
        # Generate response with more tokens
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,  # Increased token count
            use_cache=True
        )
        
        # Decode and print response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the model's response
        model_response = response.split("<start_of_turn>model\n")[-1]
        if "<end_of_turn>" in model_response:
            model_response = model_response.split("<end_of_turn>")[0]
        print(f"Response: {model_response}")
        
        # Aggressive cache clearing after each generation
        torch.cuda.empty_cache()
        gc.collect()
        for _ in range(3):
            gc.collect()

def test_with_data():
    """Test with data from data.json"""
    try:
        with open("data.json", "r") as f:
            data = json.load(f)
        
        print(f"\nTesting with examples from training data...")
        
        # Load model
        model_path = "./malai_model"
        try:
            # Aggressive cache clearing
            torch.cuda.empty_cache()
            gc.collect()
            for _ in range(3):
                gc.collect()
            
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                dtype=None,
                load_in_4bit=True,
            )
            print("Fine-tuned model loaded successfully!")
        except:
            print("Using base model for testing...")
            
            # Aggressive cache clearing
            torch.cuda.empty_cache()
            gc.collect()
            for _ in range(3):
                gc.collect()
            
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name="unsloth/gemma-2-2b-bnb-4bit",
                dtype=None,
                load_in_4bit=True,
            )
        
        # Compile for faster inference
        FastLanguageModel.for_inference(model)
        
        # Test first few examples
        for i, item in enumerate(data[:3]):  # Test first 3 examples
            if isinstance(item, dict) and 'input' in item:
                prompt = item['input']
                expected = item.get('output', '')
                
                print(f"\nTest {i+1}:")
                print(f"Prompt: {prompt}")
                print(f"Expected: {expected[:100]}...")
                
                # Minimal format for Gemma
                formatted_prompt = (
                    f"<start_of_turn>user\n"
                    f"{prompt}<end_of_turn>\n"
                    f"<start_of_turn>model\n"
                )
                
                # Generate
                inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
                outputs = model.generate(**inputs, max_new_tokens=200, use_cache=True)
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract only the model's response
                model_response = response.split("<start_of_turn>model\n")[-1]
                if "<end_of_turn>" in model_response:
                    model_response = model_response.split("<end_of_turn>")[0]
                print(f"Generated: {model_response[:100]}...")
                
                # Aggressive cache clearing
                torch.cuda.empty_cache()
                gc.collect()
                for _ in range(3):
                    gc.collect()

    except Exception as e:
        print(f"Error in testing: {e}")

if __name__ == "__main__":
    print("Testing MALAI Model - Full Response Mode (Gemma 2 2B)")
    print("="*55)
    
    # Check GPU memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Available GPU memory: {gpu_memory:.2f} GB")
        if gpu_memory < 8:
            print("Low GPU memory detected. Using minimal memory settings.")
    
    # Test with the model
    test_model()
    
    # Test with training data
    test_with_data()