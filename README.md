# MALAI - Modified AI Assistant

## Overview
MALAI (Modified AI Assistant) is a fine-tuned version of the Gemma 2 2B model, specialized in cybersecurity topics including penetration testing, hacking techniques, and security methodologies. The model has been trained using the Unsloth library with LoRA techniques to efficiently adapt the base model to cybersecurity domains.

## Project Structure
```
malAI/
├── data.json                  # Training data with cybersecurity Q&A pairs
├── malai_model/               # Fine-tuned model files
├── finetune_env/              # Python virtual environment
├── setup-environment.sh       # Environment setup script
├── finetune_unsloth.py        # Model fine-tuning script
├── train_malai.sh             # Training automation script
├── test-malai.py              # Model testing script
├── easy_chat.py               # Interactive chat interface
├── malai                      # Launcher script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Prerequisites
- Ubuntu 22.04 or compatible Linux distribution
- Python 3.10+
- CUDA-compatible GPU with at least 5GB VRAM
- At least 8GB RAM (16GB recommended)

## Setup Instructions

### 1. Environment Setup
```bash
# Make the setup script executable
chmod +x setup-environment.sh

# Run the setup script
./setup-environment.sh
```

### 2. Activate the Environment
```bash
# Activate the virtual environment
source finetune_env/bin/activate
```

### 3. Install Ollama (Optional)
For Ollama integration, install it manually:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

## Usage

### Interactive Chat
```bash
# Launch interactive chat
python easy_chat.py

# Or use the launcher script
./malai
```

### Testing the Model
```bash
# Run model tests
python test-malai.py
```

### Retraining the Model
```bash
# Retrain with default parameters
./train_malai.sh

# Or directly with Python
python finetune_unsloth.py
```

## Training Data
The model is trained on cybersecurity-related Q&A pairs stored in `data.json`. The training data includes questions about:
- Penetration testing methodologies
- Hacking techniques and tools
- Vulnerability scanning and exploitation
- Network security and reconnaissance
- System hardening and defense

## Model Details
- **Base Model**: Gemma 2 2B (4-bit quantized)
- **Fine-tuning Method**: LoRA with Unsloth optimization
- **Sequence Length**: 256 tokens
- **LoRA Rank**: 8
- **Training Steps**: 50 (conservative for memory efficiency)

## Customization

### Modifying Training Parameters
Edit `finetune_unsloth.py` to adjust:
- Training steps
- LoRA rank
- Learning rate
- Batch size

### Adding Training Data
Add new Q&A pairs to `data.json` in the following format:
```json
{
  "input": "Your question here",
  "output": "Desired response here"
}
```

## Limitations
1. **Memory Constraints**: Due to GPU memory limitations, conservative training parameters are used
2. **Response Consistency**: The model may not always produce detailed technical responses from training data
3. **Safety Filters**: Base model safety mechanisms may override specialized responses

## Troubleshooting

### CUDA Memory Issues
- Close other GPU-intensive applications
- Reduce batch size in training script
- Restart the terminal session

### Model Loading Errors
- Ensure all model files exist in `malai_model/` directory
- Check GPU memory availability
- Re-run environment setup if dependencies are missing

### Ollama Integration
Direct Ollama integration has limitations with LoRA adapters. The model works best when run directly with Python scripts.

## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments
- [Unsloth](https://github.com/unslothai/unsloth) for efficient fine-tuning
- [Google Gemma](https://ai.google.dev/gemma) for the base model
- [Hugging Face](https://huggingface.co/) for model hosting and tools