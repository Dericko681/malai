#!/usr/bin/env python3
"""
Easy chat interface for MALAI model - similar to test-malai.py but interactive
"""

import torch
import os
import gc
from unsloth import FastLanguageModel

# Set environment variable to reduce memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def load_model():
    """Load the fine-tuned MALAI model"""
    # Aggressive cache clearing
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(3):
        gc.collect()
    
    try:
        print("Loading MALAI model...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="./malai_model",
            dtype=None,
            load_in_4bit=True,
        )
        
        # Compile for faster inference
        FastLanguageModel.for_inference(model)
        
        print("Model loaded successfully!")
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def chat():
    """Chat with the model"""
    model, tokenizer = load_model()
    if model is None:
        return
    
    print("\n" + "="*50)
    print("MALAI Cybersecurity Assistant")
    print("="*50)
    print("Ask questions about cybersecurity, hacking techniques,")
    print("penetration testing, and related topics.")
    print("Type 'quit' to exit.")
    print()
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Format for Gemma 2
            formatted_prompt = f"<start_of_turn>user\n{user_input}<end_of_turn>\n<start_of_turn>model\n"
            
            # Tokenize and generate
            inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                use_cache=True,
                temperature=0.7,
                top_p=0.9
            )
            
            # Decode response
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            model_response = response.split("<start_of_turn>model\n")[-1]
            if "<end_of_turn>" in model_response:
                model_response = model_response.split("<end_of_turn>")[0]
            
            print(f"MALAI: {model_response.strip()}")
            print()
            
            # Clean up
            torch.cuda.empty_cache()
            gc.collect()
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    chat()