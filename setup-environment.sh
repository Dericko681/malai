#!/bin/bash

# MALAI Environment Setup Script
# Sets up the environment for fine-tuning the Gemma 2 2B model

set -e  # Exit on any error

echo "Setting up MALAI environment..."

# Check if running on Linux
if [[ "$OSTYPE" != "linux-gnu"* ]]; then
    echo "Warning: This script is optimized for Linux. You may need to adjust for other operating systems."
fi

# Check if virtual environment already exists
if [ ! -d "finetune_env" ]; then
    echo "Creating virtual environment..."
    python3 -m venv finetune_env
else
    echo "Virtual environment already exists."
fi

# Activate virtual environment
source finetune_env/bin/activate

# Update pip to latest version
echo "Updating pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support (compatible with CUDA 11.8)
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install Unsloth and its dependencies
echo "Installing Unsloth and dependencies..."
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Install core ML libraries
pip install transformers datasets accelerate peft bitsandbytes

# Install utilities
pip install scipy sentencepiece protobuf
pip install pandas numpy matplotlib
pip install trl

# Install additional dependencies that might be needed
pip install huggingface_hub
pip install wandb  # For experiment tracking (optional)

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "Ollama not found. To install Ollama, visit: https://ollama.com/download"
    echo "Note: Ollama installation requires sudo privileges and is not automated in this script."
else
    echo "Ollama found. Pulling Gemma 2 2B model..."
    ollama pull gemma2:2b
fi

echo ""
echo "Setup complete!"
echo "To activate the environment, run: source finetune_env/bin/activate"
echo "To deactivate, run: deactivate"
echo ""
echo "Next steps:"
echo "1. Activate the environment: source finetune_env/bin/activate"
echo "2. Test the model: python test-malai.py"
echo "3. Chat with the model: python easy_chat.py"
echo "4. Retrain the model: ./train_malai.sh"