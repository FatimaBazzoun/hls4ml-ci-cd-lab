#!/bin/bash
# Run one deployment configuration: throughput + power profiling, then latency.
# pynq_deployment.py launches power_monitor_og only during the throughput phase.
#
# Usage:
#   ./run_deployment.sh -o <power_log.txt> -m <model.bit> -f <frequency_mhz> -d <image_dimension> [-i <iterations>]
#
# Channels are fixed: --input_number_of_channels 3 --output_number_of_channels 2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

INPUT_CHANNELS=3
OUTPUT_CHANNELS=2
DEFAULT_ITERATIONS=200
NUMBER_OF_SAMPLES=10000
SAMPLING_RATE=0

OUTPUT_FILE=""
MODEL_PATH=""
FREQUENCY=""
IMAGE_DIMENSION=""
ITERATIONS="${DEFAULT_ITERATIONS}"

usage() {
    echo "Usage: $0 -o <power_log.txt> -m <model.bit> -f <frequency_mhz> -d <image_dimension> [-i <iterations>]"
    exit 1
}

while getopts "o:m:f:d:i:h" opt; do
    case "$opt" in
        o) OUTPUT_FILE="$OPTARG" ;;
        m) MODEL_PATH="$OPTARG" ;;
        f) FREQUENCY="$OPTARG" ;;
        d) IMAGE_DIMENSION="$OPTARG" ;;
        i) ITERATIONS="$OPTARG" ;;
        h) usage ;;
        *) usage ;;
    esac
done

if [[ -z "$OUTPUT_FILE" || -z "$MODEL_PATH" || -z "$FREQUENCY" || -z "$IMAGE_DIMENSION" ]]; then
    usage
fi

# Verify the overlay assets exist (a .bit needs a matching .hwh beside it).
check_model_assets() {
    local bit="$1"
    local base="${bit%.bit}"

    if [[ ! -f "$bit" ]]; then
        echo "[WARN] Bitstream not found in $(pwd): $bit"
    elif [[ ! -f "${base}.hwh" ]]; then
        echo "[WARN] Missing ${base}.hwh — PYNQ may fail to load the overlay."
    fi
}

check_model_assets "$MODEL_PATH"

# Normalize logs under the script dir to relative paths for tidy, portable output.
normalize_output_path() {
    local out="$1"
    if [[ "$out" != /* ]]; then
        printf '%s\n' "$out"
        return
    fi
    local rel="${out#"${SCRIPT_DIR}/"}"
    if [[ "$rel" != "$out" ]]; then
        printf '%s\n' "$rel"
    else
        printf '%s\n' "$out"
    fi
}

OUTPUT_FILE="$(normalize_output_path "$OUTPUT_FILE")"
MARKERS_FILE="${OUTPUT_FILE%.txt}.markers.csv"
RESULTS_FILE="${OUTPUT_FILE%.txt}.results.json"
mkdir -p "$(dirname "$OUTPUT_FILE")"

if [[ ! -x "./power_monitor_og" ]]; then
    echo "[ERROR] ./power_monitor_og not found or not executable. Build power_monitor_og.c first."
    exit 1
fi

deployment_cmd=(
    python3 pynq_deployment.py
    --model_path "$MODEL_PATH"
    --frequency "$FREQUENCY"
    --iterations "$ITERATIONS"
    --image_dimension "$IMAGE_DIMENSION"
    --input_number_of_channels "$INPUT_CHANNELS"
    --output_number_of_channels "$OUTPUT_CHANNELS"
    --markers-out "$MARKERS_FILE"
    --results-out "$RESULTS_FILE"
    --power-log "$OUTPUT_FILE"
    --power-samples "$NUMBER_OF_SAMPLES"
    --power-sampling-rate "$SAMPLING_RATE"
    --latency
)

echo "=== Deployment ==="
echo "  model:      $MODEL_PATH"
echo "  frequency:  ${FREQUENCY} MHz"
echo "  image dim:  ${IMAGE_DIMENSION}"
echo "  channels:   in=${INPUT_CHANNELS} out=${OUTPUT_CHANNELS}"
echo "  inference iterations: $ITERATIONS"
echo "  power samples:        $NUMBER_OF_SAMPLES (throughput phase only)"
echo "  power log:            $OUTPUT_FILE"
echo "  markers file:         $MARKERS_FILE"
echo "  results file:         $RESULTS_FILE"
echo "  command:    ${deployment_cmd[*]}"
echo

exec "${deployment_cmd[@]}"
