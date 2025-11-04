#!/bin/bash

# =============================================================================
# PCP-Neural Network Training and Surface Reconstruction Pipeline
# =============================================================================

set -e

# =============================================================================
# CONFIGURATION
# =============================================================================

# Оптимизации для TensorFlow на Apple Silicon
export TF_ENABLE_ONEDNN_OPTS=1
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=10
export TF_NUM_INTEROP_THREADS=4
export TF_NUM_INTRAOP_THREADS=10
export TF_MACOS_ARM64_OPT=1

# Оптимизации для Python
export PYTHONHASHSEED=0
export PYTHONOPTIMIZE=1


# Paths and Files
DATA_DIR="./data"
INPUT_PLY="input_pointcloud.ply"
OUTPUT_LOCAL="./local_models"
OUTPUT_GLOBAL="./global_models"

# Training Parameters
CUDA_DEVICE=0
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

get_latest_checkpoint() {
    local dir=$1
    if [ -d "$dir" ]; then
        # Извлекаем только номер из имени файла чекпоинта
        # Пример: model-499.data-00000-of-00001 -> 499
        ls "$dir" | grep "model-" | sort -V | tail -1 | sed 's/model-//' | sed 's/\..*//'
    else
        echo ""
    fi
}

wait_for_enter() {
    if [ "$1" = "true" ]; then
        echo -e "${YELLOW}Press Enter to continue...${NC}"
        read
    fi
}

# =============================================================================
# INITIALIZATION
# =============================================================================

print_header "PCP Neural Network Pipeline"
print_info "Starting at: $(date)"

# =============================================================================
# DEPENDENCY CHECKS
# =============================================================================

print_header "Dependency Verification"

print_step "Checking Python dependencies..."

REQUIRED_DEPS=("tensorflow" "numpy" "trimesh" "scipy" "skimage" "plyfile")

for dep in "${REQUIRED_DEPS[@]}"; do
    if check_dependency "$dep"; then
        print_success "$dep"
    else
        print_error "Please install: pip install $dep"
        exit 1
    fi
done

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

print_header "Environment Setup"

print_step "Creating directory structure..."
mkdir -p "$DATA_DIR" "$OUTPUT_LOCAL" "$OUTPUT_GLOBAL"
print_success "Directories created/verified"

print_step "Checking input data..."
if [ ! -f "$DATA_DIR/$INPUT_PLY" ]; then
    print_error "Input file not found: $DATA_DIR/$INPUT_PLY"
    print_info "Please place your PLY file in the data directory"
    exit 1
fi
print_success "Input file found: $INPUT_PLY"

print_step "Checking CUDA availability..."
if command -v nvidia-smi &> /dev/null; then
    print_success "CUDA device detected"
    print_info "Using GPU: $CUDA_DEVICE"
else
    print_warning "CUDA not detected - falling back to CPU"
fi

# =============================================================================
# TRAINING PHASE
# =============================================================================

print_header "Phase 1: Model Training"

print_step "Starting initial training phase..."
print_info "Epochs: $TRAIN_EPOCHS"
print_info "Output: $OUTPUT_LOCAL"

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
echo "║                        PIPELINE COMPLETED                         ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"
# #!/bin/bash

# # =============================================================================
# # PCP-Neural Network Training and Surface Reconstruction Pipeline
# # OPTIMIZED FOR APPLE SILICON (M4 Pro)
# # =============================================================================

# set -e

# # =============================================================================
# # CONFIGURATION - APPLE SILICON OPTIMIZED
# # =============================================================================

# # Enhanced optimizations for Apple Silicon and TensorFlow
# export TF_ENABLE_ONEDNN_OPTS=1
# export TF_CPP_MIN_LOG_LEVEL=2
# export OMP_NUM_THREADS=12  # Increased for M4 Pro
# export TF_NUM_INTEROP_THREADS=6
# export TF_NUM_INTRAOP_THREADS=12
# export TF_MACOS_ARM64_OPT=1
# export METAL_DEVICE_WRAPPER_TYPE=1
# export TF_METAL_PRECISION_MODE=float32

# # Python optimizations
# export PYTHONHASHSEED=0
# export PYTHONOPTIMIZE=1
# export PYTHONUNBUFFERED=1

# # Detect Apple Silicon
# if [[ $(uname -m) == "arm64" ]]; then
#     export TF_METAL_DEBUG=0
#     export TF_GPU_THREAD_MODE='gpu_private'
#     export TF_GPU_THREAD_COUNT=2
# fi

# # Paths and Files
# DATA_DIR="./data"
# INPUT_PLY="input_pointcloud.ply"
# OUTPUT_LOCAL="./local_models"
# OUTPUT_GLOBAL="./global_models"

# # Training Parameters - Adjusted for Apple Silicon
# TRAIN_EPOCHS=500
# FINETUNE_EPOCHS=1000
# BATCH_SIZE=1  # Keep small for memory efficiency

# # Colors for output
# RED='\033[0;31m'
# GREEN='\033[0;32m'
# YELLOW='\033[1;33m'
# BLUE='\033[0;34m'
# PURPLE='\033[0;35m'
# CYAN='\033[0;36m'
# NC='\033[0m' # No Color

# # =============================================================================
# # FUNCTIONS
# # =============================================================================

# print_header() {
#     echo -e "${PURPLE}"
#     echo "╔════════════════════════════════════════════════════════════════════╗"
#     echo "║ $1"
#     echo "╚════════════════════════════════════════════════════════════════════╝"
#     echo -e "${NC}"
# }

# print_step() {
#     echo -e "${CYAN}▶ $1${NC}"
# }

# print_success() {
#     echo -e "${GREEN}✓ $1${NC}"
# }

# print_warning() {
#     echo -e "${YELLOW}⚠ $1${NC}"
# }

# print_error() {
#     echo -e "${RED}✗ $1${NC}"
# }

# print_info() {
#     echo -e "${BLUE}ℹ $1${NC}"
# }

# check_dependency() {
#     if ! python -c "import $1" &> /dev/null; then
#         print_error "Missing dependency: $1"
#         return 1
#     fi
#     return 0
# }

# check_apple_silicon_optimizations() {
#     print_step "Checking Apple Silicon optimizations..."
    
#     if [[ $(uname -m) == "arm64" ]]; then
#         print_success "Running on Apple Silicon (ARM64)"
        
#         # Check for TensorFlow Metal support
#         if python -c "import tensorflow as tf; print('Metal Support:', tf.config.list_physical_devices('GPU'))" 2>/dev/null | grep -q "Metal"; then
#             print_success "TensorFlow Metal acceleration enabled"
#         else
#             print_warning "TensorFlow Metal not detected - using CPU fallback"
#         fi
        
#         # Check for mixed precision
#         if python -c "from tensorflow.keras import mixed_precision; print('Mixed precision available')" &> /dev/null; then
#             print_success "Mixed precision support available"
#         fi
#     else
#         print_warning "Not running on Apple Silicon - some optimizations disabled"
#     fi
# }

# get_latest_checkpoint() {
#     local dir=$1
#     if [ -d "$dir" ]; then
#         ls "$dir" | grep "model-" | sort -V | tail -1 | sed 's/model-//' | sed 's/\..*//'
#     else
#         echo ""
#     fi
# }

# setup_environment() {
#     print_header "Environment Setup - Apple Silicon Optimized"
    
#     # Create directories
#     print_step "Creating directory structure..."
#     mkdir -p "$DATA_DIR" "$OUTPUT_LOCAL" "$OUTPUT_GLOBAL"
#     print_success "Directories created/verified"
    
#     # Check input data
#     print_step "Checking input data..."
#     if [ ! -f "$DATA_DIR/$INPUT_PLY" ]; then
#         print_error "Input file not found: $DATA_DIR/$INPUT_PLY"
#         print_info "Please place your PLY file in the data directory"
#         exit 1
#     fi
#     print_success "Input file found: $INPUT_PLY"
    
#     # Apple Silicon specific checks
#     check_apple_silicon_optimizations
# }

# # =============================================================================
# # DEPENDENCY CHECKS - UPDATED FOR TENSORFLOW 2.x + METAL
# # =============================================================================

# print_header "Dependency Verification - Apple Silicon Optimized"

# print_step "Checking Python dependencies..."

# # Updated dependencies for TensorFlow 2.x + Metal
# REQUIRED_DEPS=("tensorflow" "numpy" "trimesh" "scipy" "skimage" "plyfile")

# for dep in "${REQUIRED_DEPS[@]}"; do
#     if check_dependency "$dep"; then
#         print_success "$dep"
#     else
#         print_error "Missing: $dep"
#         print_info "Install with: pip install $dep"
#         if [[ "$dep" == "tensorflow" ]]; then
#             print_info "For Apple Silicon: pip install tensorflow-macos tensorflow-metal"
#         fi
#         exit 1
#     fi
# done

# # Check TensorFlow version
# TF_VERSION=$(python -c "import tensorflow as tf; print(tf.__version__)" 2>/dev/null)
# print_info "TensorFlow version: $TF_VERSION"

# # =============================================================================
# # ENVIRONMENT SETUP
# # =============================================================================

# setup_environment

# # =============================================================================
# # TRAINING PHASE - OPTIMIZED FOR APPLE SILICON
# # =============================================================================

# print_header "Phase 1: Model Training - Apple Silicon Optimized"

# print_step "Starting initial training phase..."
# print_info "Epochs: $TRAIN_EPOCHS"
# print_info "Output: $OUTPUT_LOCAL"
# print_info "Batch Size: $BATCH_SIZE"
# print_info "Using Metal acceleration: $(if [[ $(uname -m) == "arm64" ]]; then echo "YES"; else echo "NO"; fi)"

# # Use CPU device for Apple Silicon to leverage Metal backend
# # CUDA_DEVICE is set to -1 to disable CUDA and use Metal
# python pcp.py \
#     --train \
#     --data_dir "$DATA_DIR/" \
#     --input_ply_file "$INPUT_PLY" \
#     --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
#     --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
#     --CUDA -1  # Disable CUDA, use Metal on Apple Silicon

# TRAIN_CHECKPOINT=$(get_latest_checkpoint "$OUTPUT_LOCAL")
# if [ -n "$TRAIN_CHECKPOINT" ]; then
#     print_success "Training completed - Latest checkpoint: $TRAIN_CHECKPOINT"
# else
#     print_error "Training failed - no checkpoints found"
#     exit 1
# fi

# # =============================================================================
# # FINE-TUNING PHASE
# # =============================================================================

# print_header "Phase 2: Model Fine-tuning"

# print_step "Starting fine-tuning phase..."
# print_info "Using checkpoint: $TRAIN_CHECKPOINT"
# print_info "Epochs: $FINETUNE_EPOCHS"
# print_info "Output: $OUTPUT_GLOBAL"

# python pcp.py \
#     --finetune \
#     --save_idx "$TRAIN_CHECKPOINT" \
#     --data_dir "$DATA_DIR/" \
#     --input_ply_file "$INPUT_PLY" \
#     --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
#     --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
#     --CUDA -1  # Disable CUDA, use Metal on Apple Silicon

# FINETUNE_CHECKPOINT=$(get_latest_checkpoint "$OUTPUT_GLOBAL")
# if [ -n "$FINETUNE_CHECKPOINT" ]; then
#     print_success "Fine-tuning completed - Latest checkpoint: $FINETUNE_CHECKPOINT"
# else
#     print_error "Fine-tuning failed - no checkpoints found"
#     exit 1
# fi

# # =============================================================================
# # SURFACE RECONSTRUCTION PHASE
# # =============================================================================

# print_header "Phase 3: Surface Reconstruction"

# print_step "Generating 3D mesh from point cloud..."
# print_info "Using fine-tuned checkpoint: $FINETUNE_CHECKPOINT"
# print_info "Input: $INPUT_PLY"
# print_info "Output directory: $OUTPUT_GLOBAL"

# python pcp.py \
#     --test \
#     --save_idx "$FINETUNE_CHECKPOINT" \
#     --data_dir "$DATA_DIR/" \
#     --input_ply_file "$INPUT_PLY" \
#     --OUTPUT_DIR_LOCAL "$OUTPUT_LOCAL" \
#     --OUTPUT_DIR_GLOBAL "$OUTPUT_GLOBAL" \
#     --CUDA -1  # Disable CUDA, use Metal on Apple Silicon

# # =============================================================================
# # PERFORMANCE REPORT
# # =============================================================================

# print_header "Performance Report"

# if [[ $(uname -m) == "arm64" ]]; then
#     print_success "✅ Running on Apple Silicon (M4 Pro)"
#     print_info "🚀 Metal acceleration: ENABLED"
#     print_info "🧠 Neural Engine: Available for compatible operations"
#     print_info "💾 Memory optimized for: $(sysctl -n hw.memsize | awk '{print $1/1024/1024/1024 " GB"}')"
# else
#     print_warning "⚠️  Not running on Apple Silicon - some optimizations disabled"
# fi

# # =============================================================================
# # COMPLETION
# # =============================================================================

# print_header "Pipeline Completed Successfully"

# print_success "🎉 All phases completed!"
# echo ""
# print_info "📊 Training checkpoints: $OUTPUT_LOCAL"
# print_info "🎯 Fine-tuned models: $OUTPUT_GLOBAL"
# print_info "📁 Generated meshes: $OUTPUT_GLOBAL/*.off"
# echo ""
# print_info "Generated files:"
# ls -la "$OUTPUT_GLOBAL"/*.off 2>/dev/null || print_warning "No OFF files found - check for errors"

# echo -e "${GREEN}"
# echo "╔════════════════════════════════════════════════════════════════════╗"
# echo "║                 PIPELINE COMPLETED - APPLE SILICON               ║"
# echo "╚════════════════════════════════════════════════════════════════════╝"
# echo -e "${NC}"