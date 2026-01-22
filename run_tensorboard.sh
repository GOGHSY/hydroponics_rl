#!/bin/bash

# Hydroponics RL Training Script with TensorBoard
# For Conda environments
# Run with: ./run_with_tensorboard.sh

set -e # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Function to print colored messages
print_status() {
  echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
  echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
  echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
  echo -e "${BLUE}[HYDRO]${NC} $1"
}

print_tensorboard() {
  echo -e "${CYAN}[TENSORBOARD]${NC} $1"
}

# Print banner
echo ""
echo "================================================================"
echo "   HYDROPONICS RL TRAINING WITH TENSORBOARD VISUALIZATION"
echo "================================================================"
echo ""

# Check if conda is available
if ! command -v conda &>/dev/null; then
  print_error "Conda is not installed or not in PATH."
  exit 1
fi

# Check if we're in a conda environment
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" = "base" ]; then
  print_warning "No conda environment is active (or using 'base')."
  echo ""
  read -p "Enter your conda environment name [hydro_rl]: " ENV_NAME
  ENV_NAME=${ENV_NAME:-hydro_rl}

  # Check if environment exists
  if conda env list | grep -q "^${ENV_NAME} "; then
    print_status "Activating conda environment: $ENV_NAME"
    eval "$(conda shell.bash hook)"
    conda activate $ENV_NAME
  else
    print_error "Conda environment '$ENV_NAME' does not exist!"
    echo ""
    read -p "Would you like to create it? (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
      print_status "Creating conda environment: $ENV_NAME"
      conda create -n $ENV_NAME python=3.10 -y
      conda activate $ENV_NAME
    else
      print_error "Cannot proceed without a conda environment."
      exit 1
    fi
  fi
else
  print_status "Using active conda environment: $CONDA_DEFAULT_ENV"
fi

print_status "Python: $(which python)"
print_status "Python version: $(python --version)"

# Install required packages
print_status "Checking/Installing required packages..."
pip install -q numpy gymnasium "stable-baselines3[extra]" tensorboard matplotlib torch

# Check if required files exist
print_status "Checking for required files..."
REQUIRED_FILES=("simulator.py" "env.py" "train_with_tensorboard.py" "tensorboard_callback.py")
ALL_FILES_EXIST=true

for file in "${REQUIRED_FILES[@]}"; do
  if [ ! -f "$file" ]; then
    print_error "Required file '$file' not found!"
    ALL_FILES_EXIST=false
  else
    print_status "✓ Found: $file"
  fi
done

if [ "$ALL_FILES_EXIST" = false ]; then
  print_error "Please ensure all required files are in the current directory."
  echo ""
  echo "Required files:"
  echo "  - simulator.py"
  echo "  - env.py"
  echo "  - train_with_tensorboard.py"
  echo "  - tensorboard_callback.py"
  exit 1
fi

# Create necessary directories
print_status "Creating directories..."
mkdir -p logs/tensorboard logs/eval
mkdir -p models/best_model models/checkpoints

# Ask about TensorBoard
echo ""
echo "================================================================"
print_tensorboard "TensorBoard Setup"
echo "================================================================"
echo ""
read -p "Do you want to start TensorBoard in the background? (y/n): " -n 1 -r
echo ""

TENSORBOARD_PID=""
if [[ $REPLY =~ ^[Yy]$ ]]; then
  # Check if TensorBoard is already running
  if lsof -Pi :6006 -sTCP:LISTEN -t >/dev/null 2>&1; then
    print_warning "TensorBoard is already running on port 6006"
    read -p "Kill existing process and restart? (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
      print_status "Stopping existing TensorBoard..."
      pkill -f "tensorboard.*6006" || true
      sleep 2
    fi
  fi

  print_tensorboard "Starting TensorBoard on http://localhost:6006"
  tensorboard --logdir=./logs/tensorboard --port=6006 --bind_all >/dev/null 2>&1 &
  TENSORBOARD_PID=$!
  print_tensorboard "TensorBoard PID: $TENSORBOARD_PID"
  print_tensorboard "Open in browser: http://localhost:6006"
  echo ""
  sleep 3

  # Check if TensorBoard started successfully
  if ps -p $TENSORBOARD_PID >/dev/null 2>&1; then
    print_tensorboard "✓ TensorBoard started successfully!"
  else
    print_warning "TensorBoard may not have started correctly"
  fi
fi

# Training settings
echo ""
echo "================================================================"
print_header "Training Configuration"
echo "================================================================"
echo ""
read -p "Number of training timesteps [500000]: " TIMESTEPS
TIMESTEPS=${TIMESTEPS:-500000}
print_status "Training for $TIMESTEPS timesteps"

# Confirm before starting
echo ""
echo "================================================================"
print_header "Ready to Start Training"
echo "================================================================"
echo ""
echo "Configuration:"
echo "  • Conda Environment: $CONDA_DEFAULT_ENV"
echo "  • Training Script: train_with_tensorboard.py"
echo "  • Total Timesteps: $TIMESTEPS"
echo "  • TensorBoard: $([ ! -z "$TENSORBOARD_PID" ] && echo "Running (PID: $TENSORBOARD_PID)" || echo "Not started")"
echo "  • Logs Directory: ./logs/tensorboard"
echo "  • Models Directory: ./models"
echo ""
read -p "Start training now? (y/n): " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
  print_warning "Training cancelled by user"
  if [ ! -z "$TENSORBOARD_PID" ]; then
    print_status "Stopping TensorBoard..."
    kill $TENSORBOARD_PID 2>/dev/null || true
  fi
  exit 0
fi

# Start training
echo ""
echo "================================================================"
print_header "STARTING TRAINING"
echo "================================================================"
echo ""

if [ ! -z "$TENSORBOARD_PID" ]; then
  print_tensorboard "TensorBoard is running at: http://localhost:6006"
  print_tensorboard "Open this URL in your browser to watch training progress"
  echo ""
fi

print_status "Training started at: $(date)"
echo ""

# Run training with error handling
if python train_with_tensorboard.py; then
  TRAINING_SUCCESS=true
else
  TRAINING_SUCCESS=false
fi

# Training completed or failed
echo ""
echo "================================================================"
if [ "$TRAINING_SUCCESS" = true ]; then
  print_header "✅ TRAINING COMPLETED SUCCESSFULLY!"
else
  print_error "❌ TRAINING FAILED!"
fi
echo "================================================================"
echo ""

if [ "$TRAINING_SUCCESS" = true ]; then
  print_status "Training finished at: $(date)"
  echo ""
  print_status "📁 Results:"
  echo "  • Final model: ./models/hydro_ppo_final.zip"
  echo "  • Best model: ./models/best_model/best_model.zip"
  echo "  • Checkpoints: ./models/checkpoints/"
  echo "  • TensorBoard logs: ./logs/tensorboard"
  echo ""
fi

# Handle TensorBoard
if [ ! -z "$TENSORBOARD_PID" ]; then
  echo ""
  echo "================================================================"
  print_tensorboard "TensorBoard Management"
  echo "================================================================"
  echo ""

  if ps -p $TENSORBOARD_PID >/dev/null 2>&1; then
    print_tensorboard "TensorBoard is still running (PID: $TENSORBOARD_PID)"
    print_tensorboard "URL: http://localhost:6006"
    echo ""
    read -p "Keep TensorBoard running? (y/n): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
      print_status "Stopping TensorBoard..."
      kill $TENSORBOARD_PID 2>/dev/null || true
      print_status "TensorBoard stopped"
    else
      print_tensorboard "TensorBoard will continue running"
      print_warning "To stop later, run: kill $TENSORBOARD_PID"
      print_warning "Or run: pkill -f tensorboard"
    fi
  else
    print_warning "TensorBoard process is no longer running"
  fi
fi

# Next steps
if [ "$TRAINING_SUCCESS" = true ]; then
  echo ""
  echo "================================================================"
  print_header "Next Steps"
  echo "================================================================"
  echo ""
  echo "1. View training graphs:"
  echo "   tensorboard --logdir=./logs/tensorboard"
  echo ""
  echo "2. Test the trained model:"
  echo "   python test_model.py"
  echo ""
  echo "3. Load and use the model:"
  echo "   from stable_baselines3 import PPO"
  echo "   model = PPO.load('./models/hydro_ppo_final')"
  echo ""
  echo "4. View best model:"
  echo "   model = PPO.load('./models/best_model/best_model')"
  echo ""
fi

echo "================================================================"
print_header "Script Completed"
echo "================================================================"
echo ""
