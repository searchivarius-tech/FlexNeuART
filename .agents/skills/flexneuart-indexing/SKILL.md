---
name: flexneuart-indexing
description: Build or rebuild FlexNeuART Lucene and forward indexes for specific document fields and collections.
---

# Build FlexNeuART indexes

Use the current FlexNeuART checkout. Read the applicable index script and `scripts/config.sh` for defaults. The indexing walkthrough is in `demo/basic_indexing.ipynb`.

- Resolve `COLLECT_ROOT` and the dataset name, a direct child of that root. Show the resolved path. Ask for a missing root or dataset, or present candidates if several match. Set `COLLECT_ROOT` for the commands you run.
- Ask which indexes and document fields to build. Inspect the input partitions and available fields first. Reuse the user's choices for later steps in the same task.
- For Lucene, ask for token matching or exact whole-field matching. Use `index/create_lucene_index.sh DATASET -index_field FIELD` and add `-exact_match` for whole-field matches. Show the input and output subdirectories and the default missing-field behavior. Offer overrides when needed. Give each Lucene field or mode its own output directory when keeping several indexes.
- For each forward index, ask for a field and representation. `parsedBOW` stores term counts, `parsedText` preserves term positions, `textRaw` stores original text, and `binary` reads a field from the binary companion data. Use `index/create_fwd_index.sh DATASET FIELD:TYPE`. Offer the script's optional `dataDict` or `offsetDict` layouts and `lucene` or `mapdb` storage backends separately from the field representation. Preserve configured defaults unless the user requests an override.
- Run scripts from the checkout's `scripts/` directory with the Java launchers available. Check the resolved input and output paths. The Lucene script clears existing contents and the forward script has a `-clean` option. If an operation would clear existing artifacts and the user has yet to authorize that rebuild, give the exact path and ask whether to use it or choose a new destination.
- Check each command's exit status and verify that its expected index files exist. Report the dataset, fields, chosen modes, and output paths.
