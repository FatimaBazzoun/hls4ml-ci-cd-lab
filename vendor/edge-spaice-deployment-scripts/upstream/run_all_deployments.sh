#!/bin/bash
# Run all benchmark deployment configurations (power + inference) in sequence.
#
# Usage:
#   ./run_all_deployments.sh [output_directory]
#
# Default output directory: ./power_logs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUTPUT_DIR="${1:-power_logs}"
mkdir -p "$OUTPUT_DIR"

run_config() {
    local name="$1"
    local model="$2"
    local frequency="$3"
    local image_dim="$4"
    local log_file="${OUTPUT_DIR}/${name}.txt"

    echo
    echo "################################################################"
    echo "# Config: ${name}"
    echo "################################################################"
    ./run_deployment.sh -o "$log_file" -m "$model" -f "$frequency" -d "$image_dim"
}

# model_path | frequency (MHz) | image_dimension
run_config "50k_4b_256_dim256_freq200"   "50k_4b_256.bit"   200 256
run_config "100k_4b_256_dim256_freq300"  "100k_4b_256.bit"  300 256
run_config "100k_4b_dim512_freq250"      "100k_4bit.bit"    250 512

echo
echo "All deployments finished. Power logs written to: ${OUTPUT_DIR}"
echo
python3 summarize_benchmark_table.py --power-dir "${OUTPUT_DIR}" --plot
