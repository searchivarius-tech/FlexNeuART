#!/usr/bin/env bash
set -euo pipefail

destination="${1:-$HOME/data/flexneuart_collections}"
base_url=${FLEXNEUART_SAMPLE_DATA_URL:-https://pub-c10f9f03f5304be197e6bda4c2a1929c.r2.dev}
archives=(
    wikipedia_dpr_nq_sample_bitext_2021-09-15.tar.bz2
    wikipedia_dpr_nq_sample_conf_2023-01-17.tar.bz2
    wikipedia_dpr_nq_sample_data_2021-09-15.tar.bz2
    wikipedia_dpr_nq_sample_embed_2021-09-15.tar.bz2
    wikipedia_dpr_nq_sample_models_2021-09-15.tar.bz2
)

mkdir -p "$destination"
partial=
trap 'if [[ -n "$partial" ]]; then rm -f -- "$partial"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for archive in "${archives[@]}"; do
    target="$destination/$archive"
    if [[ -f "$target" ]]; then
        printf 'Already exists: %s\n' "$target"
        continue
    fi

    printf 'Downloading %s\n' "$archive"
    partial=$(mktemp "$destination/.$archive.XXXXXX")
    curl --fail --location --retry 3 --progress-bar --output "$partial" \
        "${base_url%/}/wikipedia_dpr_nq_sample/$archive"
    chmod u=rw,go=r "$partial"
    mv -n -- "$partial" "$target"
    rm -f -- "$partial"
    partial=
done
