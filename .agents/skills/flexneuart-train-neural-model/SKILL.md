---
name: flexneuart-train-neural-model
description: Train or fine-tune a FlexNeuART neural ranker from a CEDR training export using train_nn/train_model.sh.
---

# Train a neural ranker

Run from the installed FlexNeuART scripts directory or the checkout’s `scripts/` directory. The wrapper sources `./config.sh` and uses the active environment’s `python`.

## Choose the training inputs

- Resolve `COLLECT_ROOT`, the collection name, and the CEDR export subdirectory relative to the collection’s `derived_data/`. Look for directories containing `data_query.tsv`, `data_docs.tsv`, `train_pairs.tsv`, `test_run.txt`, and `qrels.txt`. Verify all five are readable. If several exports match, show their relative paths and ask which to use.
- Ask for any missing model and device choices together. The third positional argument is a registered FlexNeuART architecture such as `vanilla_bert`. A pretrained backbone can be selected through the architecture’s model parameters. For single-device training, pass the chosen PyTorch device with `-device_name`. The wrapper defaults to `cuda:0`. Check availability with the training environment’s Python before starting.
- Ask whether to use an existing model JSON and offer relevant files under the collection’s `model_conf/`. Pass its collection-relative path with `-json_conf`. Inspect the JSON because its keys override Python command-line arguments, including device, model, and epoch count. Resolve conflicts with the requested settings before launch. Although the wrapper accepts omission of the file, the current trainer requires either `init_bert_lr` or `init_bart_lr` and defaults both to null. The wrapper exposes these through JSON. If no suitable config exists, ask for the applicable learning rate and offer to create a minimal JSON.
- Surface the effective epoch count, seed, and run label. The wrapper defaults to one epoch and seed zero. Use `-add_exper_subdir` to distinguish runs. Consult the wrapper for advanced options only as needed, such as `-batches_per_train_epoch` for a short run, `-init_model_weights` for initial weights, or `-device_qty` for distributed training.

## Launch and verify

Resolve and show the wrapper output directory using its directory settings, normally `$COLLECT_ROOT/<collection>/derived_data/ir_models/<model>/<optional-run-label>/<seed>/`. The wrapper clears an existing run directory before starting Python. Check the resolved path stays under the intended model directory. If it contains previous work, choose a fresh label or obtain explicit approval to replace that run. Check any JSON overrides to input or output paths as well.

Example using the Wikipedia demo’s collection-relative config and derived-data-relative training export, with `COLLECT_ROOT` exported in the shell:

```sh
./train_nn/train_model.sh wikipedia_dpr_nq_sample cedr_train/text_raw vanilla_bert \
  -device_name cuda:0 -json_conf model_conf/vanilla_bert.json \
  -add_exper_subdir demo_run -epoch_qty 1 -seed 0
```

Use the selected values when launching. Check the exit status, inspect `train.log`, and verify `train_stat.json` and the saved checkpoint in the effective output location. Validation normally produces `model.best`. Without final validation, check for the final epoch snapshot `model.<epoch>`. Report the actual checkpoint and log paths.
