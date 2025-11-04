#!/bin/bash

# =============================================================================
# PCP-Neural Network Training and Surface Reconstruction Pipeline
# OPTIMIZED FOR LINUX WITH GPU SUPPORT
# =============================================================================

set -e

# =============================================================================
# CONFIGURATION - LINUX GPU OPTIMIZED
# =============================================================================

# CUDA and TensorFlow optimizations
export TF_CPP_MIN_LOG_LEVEL=2
export TF_GPU_THREAD_MODE='gpu_private'
export TF_GPU_THREAD_COUNT=2
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Python optimizations
export PYTHONHASHSEED=0
export PYTHONOPTIMIZE=1
export PYTHONUNBUFFERED=1

# Paths and Files
DATA_DIR="./data"
INPUT_PLY="input_pointcloud.ply"
OUTPUT_LOCAL="./local_models"
OUTPUT_GLOBAL="./global_models"

# Training Parameters
CUDA_DEVICE=0  # Use GPU 0
TRAIN_EPOCHS=500
FINETUNE_EPOCHS=1000

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# =============================================================================
# FUNCTIONS
# =============================================================================

print_header() {
    echo -e "${PURPLE}"
    echo "╔════════════════════════════════════════════════════════════════════╗"
    echo "║ $1"
    echo "╚════════════════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

print_step() {
    echo -e "${CYAN}▶ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

check_dependency() {
    if ! python -c "import $1" &> /dev/null; then
        print_error "Missing dependency: $1"
        return 1
    fi
    return 0
}

check_gpu_availability() {
    print_step "Checking GPU availability..."
    
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
        print_success "NVIDIA GPU detected: $GPU_INFO"
        
        # Check CUDA
        if command -v nvcc &> /dev/null; then
            CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}')
            print_success "CUDA version: $CUDA_VERSION"
        else
            print_warning "CUDA compiler not found, but GPU detected"
        fi
        
        # Check TensorFlow GPU access
        if python -c "import tensorflow as tf; print('TensorFlow GPU devices:', tf.config.list_physical_devices('GPU'))" 2>/dev/null | grep -q "GPU"; then
            print_success "TensorFlow GPU access: ENABLED"
            return 0
        else
            print_warning "TensorFlow cannot access GPU"
            return 1
        fi
    else
        print_warning "No NVIDIA GPU detected - falling back to CPU"
        return 1
    fi
}

get_latest_checkpoint() {
    local dir=$1
    if [ -d "$dir" ]; then
        ls "$dir" | grep "model-" | sort -V | tail -1 | sed 's/model-//' | sed 's/\..*//'
    else
        echo ""
    fi
}

setup_environment() {
    print_header "Environment Setup - Linux GPU Optimized"
    
    # Create directories
    print_step "Creating directory structure..."
    mkdir -p "$DATA_DIR" "$OUTPUT_LOCAL" "$OUTPUT_GLOBAL"
    print_success "Directories created/verified"
    
    # Check input data
    print_step "Checking input data..."
    if [ ! -f "$DATA_DIR/$INPUT_PLY" ]; then
        print_error "Input file not found: $DATA_DIR/$INPUT_PLY"
        print_info "Please place your PLY file in the data directory"
        exit 1
    fi
    print_success "Input file found: $INPUT_PLY"
    
    # GPU checks
    if check_gpu_availability; then
        export CUDA_VISIBLE_DEVICES=$CUDA_DEVICE
        print_success "Using GPU: $CUDA_DEVICE"
    else
        print_warning "Using CPU for computation"
        export CUDA_VISIBLE_DEVICES=""
    fi
}

# =============================================================================
# DEPENDENCY CHECKS
# =============================================================================

print_header "Dependency Verification - Linux GPU"

print_step "Checking Python dependencies..."

REQUIRED_DEPS=("tensorflow" "numpy" "trimesh" "scipy" "skimage" "plyfile")

for dep in "${REQUIRED_DEPS[@]}"; do
    if check_dependency "$dep"; then
        print_success "$dep"
    else
        print_error "Missing: $dep"
        print_info "Install with: pip install $dep"
        if [[ "$dep" == "tensorflow" ]]; then
            print_info "For GPU support: pip install tensorflow-gpu"
        fi
        exit 1
    fi
done

# Check TensorFlow version and GPU access
TF_VERSION=$(python -c "import tensorflow as tf; print(tf.__version__)" 2>/dev/null)
print_info "TensorFlow version: $TF_VERSION"

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

setup_environment

# =============================================================================
# TRAINING PHASE - GPU OPTIMIZED
# =============================================================================

print_header "Phase 1: Model Training - GPU Optimized"

print_step "Starting initial training phase..."
print_info "Epochs: $TRAIN_EPOCHS"
print_info "Output: $OUTPUT_LOCAL"
print_info "GPU Device: $CUDA_DEVICE"

python pcp.py \
    --train \
    --data_dir "$DATA_DIR/" \
    --input_ply_file "$INPUT_PLY" \
    --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
    --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
    --CUDA "$CUDA_DEVICE"

TRAIN_CHECKPOINT=$(get_latest_checkpoint "$OUTPUT_LOCAL")
if [ -n "$TRAIN_CHECKPOINT" ]; then
    print_success "Training completed - Latest checkpoint: $TRAIN_CHECKPOINT"
else
    print_error "Training failed - no checkpoints found"
    exit 1
fi

# =============================================================================
# FINE-TUNING PHASE
# =============================================================================

print_header "Phase 2: Model Fine-tuning"

print_step "Starting fine-tuning phase..."
print_info "Using checkpoint: $TRAIN_CHECKPOINT"
print_info "Epochs: $FINETUNE_EPOCHS"
print_info "Output: $OUTPUT_GLOBAL"

python pcp.py \
    --finetune \
    --save_idx "$TRAIN_CHECKPOINT" \
    --data_dir "$DATA_DIR/" \
    --input_ply_file "$INPUT_PLY" \
    --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
    --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
    --CUDA "$CUDA_DEVICE"

FINETUNE_CHECKPOINT=$(get_latest_checkpoint "$OUTPUT_GLOBAL")
if [ -n "$FINETUNE_CHECKPOINT" ]; then
    print_success "Fine-tuning completed - Latest checkpoint: $FINETUNE_CHECKPOINT"
else
    print_error "Fine-tuning failed - no checkpoints found"
    exit 1
fi

# =============================================================================
# SURFACE RECONSTRUCTION PHASE
# =============================================================================

print_header "Phase 3: Surface Reconstruction"

print_step "Generating 3D mesh from point cloud..."
print_info "Using fine-tuned checkpoint: $FINETUNE_CHECKPOINT"
print_info "Input: $INPUT_PLY"
print_info "Output directory: $OUTPUT_GLOBAL"

python pcp.py \
    --test \
    --save_idx "$FINETUNE_CHECKPOINT" \
    --data_dir "$DATA_DIR/" \
    --input_ply_file "$INPUT_PLY" \
    --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
    --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
    --CUDA "$CUDA_DEVICE"

# =============================================================================
# PERFORMANCE REPORT
# =============================================================================

print_header "Performance Report"

if command -v nvidia-smi &> /dev/null; then
    print_success "✅ Running with GPU acceleration"
    print_info "🎯 GPU Device: $CUDA_DEVICE"
    print_info "💾 GPU Memory usage:"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
else
    print_warning "⚠️  Running on CPU - consider using GPU for better performance"
fi

# =============================================================================
# COMPLETION
# =============================================================================

print_header "Pipeline Completed Successfully"

print_success "🎉 All phases completed!"
echo ""
print_info "📊 Training checkpoints: $OUTPUT_LOCAL"
print_info "🎯 Fine-tuned models: $OUTPUT_GLOBAL"
print_info "📁 Generated meshes: $OUTPUT_GLOBAL/*.off"
echo ""
print_info "Generated files:"
ls -la "$OUTPUT_GLOBAL"/*.off 2>/dev/null || print_warning "No OFF files found - check for errors"

echo -e "${GREEN}"
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║                 PIPELINE COMPLETED - LINUX GPU                   ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"