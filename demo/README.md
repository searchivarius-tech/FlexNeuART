This directory has notebooks covering all essential functionality of FlexNeuART. The notebooks should be explored in the following order:

1. [Installation](installation.ipynb)
2. [Basic data preparation and processing (including generation of dense embeddings)](basic_data_preparation_and_processing.ipynb)
3. [Basic indexing (inverted and forward indices)](basic_indexing.ipynb)
4. [Training a neural model: vanilla BERT ranker](train_neural_model.ipynb)
5. [Training IBM Model 1 (non-neural lexical translation model)](train_model1.ipynb)
6. Basic experimentaion:

    i. [Tuning BM25 and IBM Model 1](experimentation_tuning_bm25_and_bm25_model1.ipynb)
    
    ii. [Testing models that do not require training a fusion model (no learning to rank)](experimentation_testing_no_need_to_train_fusion.ipynb)
    
    iii. [Learning to rank (LETOR): training & testing fusion models](experimentation_train_fusion_models.ipynb)
7. [Python API](py_api_demo.ipynb)
8. [Using k-NN search on dense and dense-sparse embeddings](cand_generator_nmslib.ipynb)
9. [Data processing: Special cases (e.g., answer-based QRELs and bitext from QRELs)](special_data_processing.ipynb)

## Download the Wikipedia DPR Natural Questions sample

The [sample download script](download_wikipedia_dpr_nq_sample.sh) saves the
archives used in the data preparation notebook. Run it from the repository root.

```sh
bash demo/download_wikipedia_dpr_nq_sample.sh
```

The default destination is `$HOME/data/flexneuart_collections`. Pass a directory
as the first argument to save the archives elsewhere. Extract the archives
using the steps in the data preparation notebook.

## Set TREC run IDs

The run ID is the sixth column in each TREC run. Set `runId` on an experiment
descriptor entry to give that experiment its own ID.

```json
[
  {"experSubdir": "bm25", "testOnly": 1, "testPart": "dev", "runId": "bm25-title"}
]
```

Use `./exper/run_experiments.sh COLLECTION DESCRIPTOR -run_id batch-id` to set
the ID for entries that omit `runId`. If you omit both settings, the runner uses
`default_run_id`. When calling `run_one_experiment.sh` directly, use `-run_id ID`
to override the same default. IDs must be non-empty and contain no whitespace.

## Cache TREC runs

From the installed scripts directory, set `COLLECT_ROOT` and invoke
`./exper/cache_runs.sh COLLECTION DESCRIPTOR TEST_SET [options]`. For example:

```sh
./exper/cache_runs.sh wikipedia_dpr_nq_sample \
  exper_desc.best/bm25_model1_from_qrels.json dev \
  --cache-subdir bm25_model1_generated
```

The descriptor can be absolute or collection-relative. For a multi-entry
descriptor, select one entry with `--exper-subdir` and its full `experSubdir`
value. For a single entry this is inferred. With `feat_exper/bm25_model1`,
the example copies `results/dev/feat_exper/bm25_model1/trec_runs/run_100.bz2`
to `derived_data/trec_runs_cached/bm25_model1_generated/dev/run_100.bz2`.
The default cache name is the final component of `experSubdir`. To choose the
entire destination, use `--dst-dir` with an absolute or collection-relative path.

Depth defaults to 100. Use `-test_cand_qty_list 10,100` to cache multiple
depths. The extractor or `-model1_subdir` selects the Model 1 data. Other runner
options include `-train_part`, `-thread_qty`, `-max_num_query_test`, and
`-skip_eval`. The wrapper automatically skips evaluation for the `train` test set.

If the experiment already exists, use `--reuse` to copy its runs or `--rerun`
to clean and regenerate the selected experiment. The wrapper verifies all
requested archives before replacing their cached copies.
