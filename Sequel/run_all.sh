# run_all.sh
# Master script to run all experiments for the assignment

set -e  # Exit on error

echo "=============================================="
echo "DRL Automated Testing - Running All Experiments"
echo "=============================================="
echo ""

# Color codes for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Flask app is running (for password app)
check_flask() {
    echo -e "${BLUE}Checking if Flask app is running...${NC}"
    if curl -s http://localhost:8000 > /dev/null; then
        echo -e "${GREEN}✓ Flask app is running${NC}"
        return 0
    else
        echo -e "${YELLOW}⚠ Flask app not running. Please start it in another terminal:${NC}"
        echo "  cd 'Original apps/Password' && python app.py"
        read -p "Press enter when Flask app is ready..."
    fi
}

# Create directories
setup_dirs() {
    echo -e "${BLUE}Setting up directories...${NC}"
    mkdir -p models logs results comparison notebooks
    echo -e "${GREEN}✓ Directories created${NC}"
}

# Train a model
train_model() {
    local config=$1
    local name=$(basename $config .yaml)
    
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}Training: ${name}${NC}"
    echo -e "${BLUE}========================================${NC}"
    
    python src/train.py -c $config
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Training completed: ${name}${NC}"
    else
        echo -e "${YELLOW}⚠ Training failed: ${name}${NC}"
    fi
}

# Evaluate a model
evaluate_model() {
    local model_pattern=$1
    local config=$2
    local output_name=$3
    
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}Evaluating: ${output_name}${NC}"
    echo -e "${BLUE}========================================${NC}"
    
    # Find the most recent model matching pattern
    local model=$(ls -t models/${model_pattern}/final_model.zip 2>/dev/null | head -1)
    
    if [ -z "$model" ]; then
        echo -e "${YELLOW}⚠ Model not found: ${model_pattern}${NC}"
        return 1
    fi
    
    python src/evaluate.py \
        -m "$model" \
        -c "$config" \
        -n 100 \
        -o "results/${output_name}"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Evaluation completed: ${output_name}${NC}"
    else
        echo -e "${YELLOW}⚠ Evaluation failed: ${output_name}${NC}"
    fi
}

# Compare models
compare_models() {
    local app=$1
    local output_name=$2
    shift 2
    local result_dirs=("$@")
    
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}Comparing: ${output_name}${NC}"
    echo -e "${BLUE}========================================${NC}"
    
    # Build result directory arguments
    local result_args=""
    for dir in "${result_dirs[@]}"; do
        result_args="$result_args results/$dir"
    done
    
    # Build log directory arguments
    local log_args=""
    for dir in "${result_dirs[@]}"; do
        # Extract base name for log directory
        local log_dir=$(echo $dir | sed 's/_seed[0-9]*_[0-9]*_[0-9]*//')
        if [ -d "logs/${log_dir}"* ]; then
            log_args="$log_args $(ls -d logs/${log_dir}* 2>/dev/null | head -1)"
        fi
    done
    
    python src/compare.py \
        -r $result_args \
        $([ -n "$log_args" ] && echo "-l $log_args") \
        --app $app \
        -o "comparison/${output_name}"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Comparison completed: ${output_name}${NC}"
    else
        echo -e "${YELLOW}⚠ Comparison failed: ${output_name}${NC}"
    fi
}

# Main execution
main() {
    echo -e "${BLUE}Starting at: $(date)${NC}"
    echo ""
    
    # Setup
    setup_dirs
    
    # ==========================================
    # WORDLE EXPERIMENTS
    # ==========================================
    
    echo ""
    echo -e "${GREEN}=============================================="
    echo -e "WORDLE EXPERIMENTS"
    echo -e "==============================================${NC}"
    
    # Experiment 1: Algorithm Comparison (PPO, A2C, DQN)
    echo ""
    echo -e "${YELLOW}Experiment 1: Algorithm Comparison${NC}"
    
    train_model "configs/wordle_ppo_explorer.yaml"
    train_model "configs/wordle_a2c_validator.yaml"
    train_model "configs/wordle_dqn_survivor.yaml"
    
    evaluate_model "wordle_ppo_explorer_seed42*" "configs/wordle_ppo_explorer.yaml" "wordle_ppo_explorer"
    evaluate_model "wordle_a2c_validator_seed42*" "configs/wordle_a2c_validator.yaml" "wordle_a2c_validator"
    evaluate_model "wordle_dqn_survivor_seed42*" "configs/wordle_dqn_survivor.yaml" "wordle_dqn_survivor"
    
    compare_models "wordle" "wordle_algorithms" \
        "wordle_ppo_explorer" "wordle_a2c_validator" "wordle_dqn_survivor"
    
    # Experiment 2: Persona Comparison (Explorer vs Speedrunner)
    echo ""
    echo -e "${YELLOW}Experiment 2: Persona Comparison${NC}"
    
    train_model "configs/wordle_ppo_speedrunner.yaml"
    
    evaluate_model "wordle_ppo_speedrunner_seed42*" "configs/wordle_ppo_speedrunner.yaml" "wordle_ppo_speedrunner"
    
    compare_models "wordle" "wordle_personas" \
        "wordle_ppo_explorer" "wordle_ppo_speedrunner"
    
    # ==========================================
    # PASSWORD APP EXPERIMENTS
    # ==========================================
    
    echo ""
    echo -e "${GREEN}=============================================="
    echo -e "PASSWORD APP EXPERIMENTS"
    echo -e "==============================================${NC}"
    
    check_flask
    
    # Experiment 1: Persona Comparison (Explorer vs Speedrunner)
    echo ""
    echo -e "${YELLOW}Experiment 1: Persona Comparison${NC}"
    
    train_model "configs/password_ppo_explorer.yaml"
    train_model "configs/password_ppo_speedrunner.yaml"
    
    evaluate_model "password_ppo_explorer_seed42*" "configs/password_ppo_explorer.yaml" "password_ppo_explorer"
    evaluate_model "password_ppo_speedrunner_seed42*" "configs/password_ppo_speedrunner.yaml" "password_ppo_speedrunner"
    
    compare_models "password" "password_personas" \
        "password_ppo_explorer" "password_ppo_speedrunner"
    
    # Experiment 2: Algorithm Comparison (PPO vs A2C)
    echo ""
    echo -e "${YELLOW}Experiment 2: Algorithm Comparison${NC}"
    
    train_model "configs/password_a2c_explorer.yaml"
    
    evaluate_model "password_a2c_explorer_seed42*" "configs/password_a2c_explorer.yaml" "password_a2c_explorer"
    
    compare_models "password" "password_algorithms" \
        "password_ppo_explorer" "password_a2c_explorer"
    
    # ==========================================
    # SUMMARY
    # ==========================================
    
    echo ""
    echo -e "${GREEN}=============================================="
    echo -e "ALL EXPERIMENTS COMPLETED"
    echo -e "==============================================${NC}"
    echo ""
    echo -e "${BLUE}Finished at: $(date)${NC}"
    echo ""
    echo -e "${GREEN}Results available in:${NC}"
    echo "  - models/     (trained models)"
    echo "  - logs/       (training logs)"
    echo "  - results/    (evaluation results)"
    echo "  - comparison/ (comparison plots and tables)"
    echo ""
    echo -e "${YELLOW}Next steps:${NC}"
    echo "  1. Review comparison plots in comparison/"
    echo "  2. Open notebooks/analysis.ipynb for detailed analysis"
    echo "  3. Check comparison/**/comparison_table.csv for metrics"
    echo ""
}

# Run main function
main "$@"