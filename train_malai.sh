#!/bin/bash

# MALAI Training Script using Unsloth - Gemma 2 2B Version

echo "MALAI Training Pipeline (Gemma 2 2B)"
echo "==================================="

# Check if virtual environment exists
if [ ! -d "finetune_env" ]; then
    echo "Virtual environment not found. Running setup..."
    bash setup-environment.sh
fi

# Activate virtual environment
echo "Activating virtual environment..."
source finetune_env/bin/activate

# Set environment variable to reduce memory fragmentation (as per memory guidelines)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Checking GPU memory..."
python -c "
import torch
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'Available GPU memory: {gpu_memory:.2f} GB')
    if gpu_memory < 8:
        print('Low GPU memory detected. Using minimal memory settings.')
else:
    print('No CUDA GPU detected. Training will use CPU (slow).')
"

# Aggressive GPU cache clearing before starting
python -c "
import torch
import gc
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(5):
        gc.collect()
    print('GPU cache aggressively cleared.')
"

# Check if Gemma 2 2B model is available
echo "Checking for Gemma 2 2B model..."
if ollama list | grep -q gemma2; then
    echo "✓ Gemma 2 2B model is available"
else
    echo "⚠ Gemma 2 2B model not found. Pulling..."
    ollama pull gemma2:2b
    echo "✓ Gemma 2 2B model pulled successfully"
fi

# Run fine-tuning
echo "Starting fine-tuning with Unsloth (Gemma 2 2B minimal memory mode)..."
python finetune_unsloth.py

# Check if fine-tuning was successful
if [ $? -eq 0 ]; then
    echo "Fine-tuning completed successfully!"
    
    # Aggressive GPU cache clearing before testing
    python -c "
import torch
import gc
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    for _ in range(5):
        gc.collect()
    print('GPU cache aggressively cleared before testing.')
"
    
    # Run tests
    echo "Running tests..."
    python test-malai.py
    
    echo ""
    echo "Training pipeline completed!"
    echo "==========================="
    echo "To deploy your model with Ollama:"
    echo "1. Make sure Ollama is running (ollama serve)"
    echo "2. Run: python deploy_to_ollama.py"
    echo "3. Run the model: ollama run malai"
else
    echo "Fine-tuning failed. Check the error messages above."
    echo ""
    echo "If you encountered a CUDA out of memory error, try these solutions:"
    echo "1. Close all other applications"
    echo "2. Restart your computer to free up GPU memory"
    echo "3. The minimal settings are already applied (256 seq length, rank 8)"
    echo "4. Consider using a cloud GPU service for training"
    exit 1
fi