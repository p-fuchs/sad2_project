#!/bin/bash

set -uo pipefail

LOCAL_DATASETS_PATH="$(pwd)/datasets"
LOCAL_RESULTS_PATH="$(pwd)/bnf_results"

# Generate datasets
python3 -m scripts.generate_datasets

# Remove old results
rm -rf "$LOCAL_RESULTS_PATH"
mkdir -p "$LOCAL_RESULTS_PATH"

# Build Docker image
docker build -t smutny_projekt:latest --progress=plain .

# Function to print big red error
print_big_error() {
    local message="$1"
    # Red color: \033[1;41m (bright + red background), reset: \033[0m
    echo -e "\n\033[1;41m🚨🚨🚨 BIG ERROR 🚨🚨🚨\033[0m"
    echo -e "\033[1;41m$message\033[0m\n"
}

# Iterate over each subdirectory in datasets
for subdir in "$LOCAL_DATASETS_PATH"/*/; do
    subfolder_name=$(basename "$subdir")
    echo "Processing dataset: $subfolder_name"

    # Create corresponding subfolder in results
    mkdir -p "$LOCAL_RESULTS_PATH/$subfolder_name"

    # Run Docker for this subdataset
    docker run \
        --rm \
        -v "$subdir":/datasets \
        -v "$LOCAL_RESULTS_PATH/$subfolder_name":/results \
        smutny_projekt:latest

    EXIT_STATUS=$?

    # Check exit code
    if [ $EXIT_STATUS -ne 0 ]; then
        print_big_error "Docker run failed for dataset: $subfolder_name (exit code $EXIT_STATUS)"
        exit 1
    fi
done

echo -e "\n✅ All BNFinder runs completed successfully!"

# Run evaluation
echo -e "\n=========================================="
echo "Running Evaluation Metrics"
echo "=========================================="

uv run python -m scripts.evaluate_experiments

EVAL_EXIT_STATUS=$?

if [ $EVAL_EXIT_STATUS -ne 0 ]; then
    print_big_error "Evaluation failed (exit code $EVAL_EXIT_STATUS)"
    exit 1
fi

echo -e "\n✅ Evaluation completed successfully!"
echo "Results saved to: results/evaluation_results.csv"
