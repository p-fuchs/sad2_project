#!/usr/bin/env bash

set -uo pipefail  # note: remove -e so script doesn’t exit on error

INPUT_FOLDER="${NETWORK_DATASET_FOLDER:-/datasets}"
OUTPUT_FOLDER="${RESULTS_FOLDER:-/results}"

echo "Using input folder:  $INPUT_FOLDER"
echo "Using output folder: $OUTPUT_FOLDER"

mkdir -p "$OUTPUT_FOLDER"

SCORES=(BDE MDL)

for file in "$INPUT_FOLDER"/*.txt; do
  [[ -e "$file" ]] || continue

  base="$(basename "$file" .txt)"

  for score in "${SCORES[@]}"; do
    output="$OUTPUT_FOLDER/${base}_${score}.py"

    echo "Processing: $file (score=$score)"
    echo "→ Output: $output"

    # Run bnf and catch errors
    if ! bnf -e "$file" -c "$output" -s "$score" -v; then
      echo "⚠ Error processing $file with score $score" >&2
      exit 3
      # optionally continue to next score/file
    fi
  done
done

exit 0
