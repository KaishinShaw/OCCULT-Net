#!/usr/bin/env bash
set -euo pipefail

TAR_PATH="${1:?usage: bash 01_extract_archive.sh <path-to-<SOURCE_ARCHIVE_NAME>> <output-root>}"
ROOT="${2:?usage: bash 01_extract_archive.sh <path-to-<SOURCE_ARCHIVE_NAME>> <output-root>}"

mkdir -p "${ROOT}/<DATASET_NAME>/raw" "${ROOT}/<COHORT_EXT>/raw" "${ROOT}/<COHORT_INT>/raw"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Extracting to $TMP ..."
cd "$TMP" && tar -xzf "$TAR_PATH" <MERGED_DIR> <COHORT_EXT> <COHORT_INT>

declare -A MAP=(
    ["<MERGED_DIR>"]="<DATASET_NAME>"
    ["<COHORT_EXT>"]="<COHORT_EXT>"
    ["<COHORT_INT>"]="<COHORT_INT>"
)
for src in <MERGED_DIR> <COHORT_EXT> <COHORT_INT>; do
    dst="${MAP[$src]}"
    mv "${TMP}/${src}/dat_files"     "${ROOT}/${dst}/raw/"
    mv "${TMP}/${src}/CB_label.csv"  "${ROOT}/${dst}/raw/"
    mv "${TMP}/${src}/OMI_label.csv" "${ROOT}/${dst}/raw/"
done

for f in "${ROOT}"/*/raw/CB_label.csv "${ROOT}"/*/raw/OMI_label.csv; do
    if ! iconv -f utf-8 "$f" -o /dev/null 2>/dev/null; then
        echo "Normalizing $f (GB18030 -> UTF-8)"
        iconv -f gb18030 -t utf-8 "$f" > "$f.utf8" && mv "$f.utf8" "$f"
    fi
done

echo "Extraction complete:"
for d in <DATASET_NAME> <COHORT_EXT> <COHORT_INT>; do
    n=$(find "${ROOT}/${d}/raw/dat_files" -name "*.dat" | wc -l)
    echo "  ${d}: ${n} .dat files"
done
