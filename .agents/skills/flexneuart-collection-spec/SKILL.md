---
name: flexneuart-collection-spec
description: Draft a FlexNeuART publishing spec by running deterministic resource discovery.
---

# Draft a FlexNeuART publishing spec

Use the dataset path the user supplies, or resolve the dataset name under
`COLLECT_ROOT`. Ask for a missing location and confirm the resolved dataset path
in the handoff. Ask for query and document field lists if the user has a
preference. Omitted lists select all fields. An empty list selects IDs alone.

From the FlexNeuART checkout, run
`python -m scripts.resources.collection discover --root DATASET_PATH`.
The default draft is `publish-spec.yaml` at the dataset root. Use `--output`
for a requested location or a clearly named sibling if the default exists.
Pass the user's field lists with `--query-fields` and `--document-fields`.
When revising a spec, pass it with `--base-spec` and choose a separate output.
Pass any user-supplied exclusions with `--exclude-path`.

Return the draft path and the command's diagnostics. Hand the draft back for
review before preparation or upload. See `scripts/resources/README.md` for
command options.
