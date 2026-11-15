#!/bin/bash
LOG_DIR="${1:-.}"
OUTPUT_FILE="${LOG_DIR}/gpu_usage_log.csv"

echo "Timestamp, GPU_ID, Memory_Used_MB" > $OUTPUT_FILE

echo "Logging GPU usage to $OUTPUT_FILE..."
while true; do
    # Capture timestamp and memory usage for GPU 0 (adjust ID if needed)
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits >> $OUTPUT_FILE
    sleep 0.5 # Sample every 500ms to catch spikes
done