#!/usr/bin/env bash
# Count query and document JSONL records by input partition.
set -eo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
  printf 'Usage: COLLECT_ROOT=/path/to/collections %s COLLECTION\n' "$0" >&2
  exit 1
fi

scripts_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
source "$scripts_dir/common_proc.sh"
source "$scripts_dir/config.sh"

input_dir="$COLLECT_ROOT/$1/$INPUT_DATA_SUBDIR"
if [[ ! -d "$input_dir" ]]; then
  printf 'Input data directory does not exist: %s\n' "$input_dir" >&2
  exit 1
fi

count_records() {
  local file=$1
  case "$file" in
    *.gz)  gzip -dc < "$file" ;;
    *.bz2) bzip2 -dc < "$file" ;;
    *)     cat < "$file" ;;
  esac | LC_ALL=C awk '/[^[:space:]]/ { count++ } END { print count + 0 }'
}

printf 'Partition\tKind\tRecords\tFile\n'
found=0
for partition in "$input_dir"/*/; do
  [[ -d "$partition" ]] || continue
  name=${partition%/}
  name=${name##*/}
  for kind in queries documents; do
    if [[ "$kind" == queries ]]; then
      filename=$QUESTION_FILE_JSONL
    else
      filename=$ANSWER_FILE_JSONL
    fi
    files=()
    for suffix in '' .gz .bz2; do
      file="$partition$filename$suffix"
      if [[ -f "$file" ]]; then
        files+=("$file")
      fi
    done
    if [[ ${#files[@]} -gt 1 ]]; then
      printf 'Multiple versions of %s in %s\n' "$filename" "$partition" >&2
      exit 1
    fi
    if [[ ${#files[@]} -eq 1 ]]; then
      count=$(count_records "${files[0]}")
      printf '%s\t%s\t%s\t%s\n' "$name" "$kind" "$count" "${files[0]##*/}"
      found=1
    fi
  done
done

if [[ "$found" -eq 0 ]]; then
  printf 'No query or document JSONL files found under %s\n' "$input_dir" >&2
  exit 1
fi
