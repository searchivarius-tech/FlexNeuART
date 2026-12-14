---
name: flexneuart-model1
description: Prepare aligned bitext and train, filter, or verify a FlexNeuART IBM Model 1 artifact with MGIZA.
---

# Train FlexNeuART Model 1

Use `demo/train_model1.ipynb` for training and filtering and `demo/special_data_processing.ipynb` for bitext generation. Check `scripts/config.sh` and the relevant GIZA scripts for the checkout's defaults. Run commands from `scripts/` with FlexNeuART Java launchers and `scripts/mgiza` available.

- Resolve `COLLECT_ROOT` and the dataset name, a direct child of that root. Show the resolved dataset path and ask when either value is missing or ambiguous. Ask which operations the user needs. Carry forward any field and output choices already established.
- Ask whether to use existing bitext or generate it. For existing files, ask for the bitext subdirectory under `derived_data` and the field. Verify that `answer_FIELD` and `question_FIELD` exist and have matching, nonzero line counts. Answer lines are the source and question lines are the target.
- To generate bitext, ask for the query and qrels partition under `input_data`, document forward-index field, query field, maximum document-to-query word ratio, and bitext output subdirectory under `derived_data`. Verify the required inputs and forward index. Call `giza/export_bitext_plain.sh DATASET DOC_FIELD QUERY_FIELD MAX_RATIO -bitext_in_subdir PARTITION -bitext_out_subdir BITEXT`. The script reads `qrels.txt` from that partition.
- For training, ask for the field, bitext subdirectory, sampling probability, and Model 1 output subdirectory. Show the configured `GIZA_ITER_QTY`. Call `giza/create_tran.sh DATASET FIELD -bitext_subdir BITEXT -model1_subdir MODEL_DIR -sample_prob PROBABILITY`. If the existing `FIELD.orig` directory would be cleared and the user has yet to authorize that rebuild, show its path and ask whether to use it or choose another model directory.
- For filtering, ask for the Model 1 directory, field, minimum translation probability, and maximum number of frequent vocabulary words. Check the forward index for the same field and call `giza/filter_tran_table_and_voc.sh DATASET FIELD MIN_PROB MAX_WORDS -model1_subdir MODEL_DIR`.
- Check the command outcomes and report the resolved model directory, including the source and target vocabularies and the translation table for the configured iteration. When validating a publishable artifact, run a BM25 + Model 1 query if the corresponding experiment and indexes are available.
