#!/usr/bin/env python3
"""Train tiny rankers with both FlexNeuART versions and check checkpoint parity."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


_SCORE = """
import json
import torch
from flexneuart.models.base import ModelSerializer

torch.set_num_threads(1)
holder = ModelSerializer.load_all(CHECKPOINT)
holder.model.eval()
with torch.inference_mode():
    scores = []
    for batch in ([PAIRS[0]], PAIRS):
        queries, docs = zip(*batch)
        features = holder.model.featurize(holder.max_query_len, holder.max_doc_len, queries, docs)
        scores.extend(holder.model(*features).tolist())
print("MIGRATION_SCORES", json.dumps(scores))
"""

_MODELS = {
    "vanilla_bert_stand": {},
    "parade_transf_pretr": {"model.window_size": 10, "model.stride": 7, "init_aggreg_lr": 0.0001},
}
_PROBES = [
    ("short query", "short document"),
    ("query", "document " * 10),
    ("query", "document " * 11),
    ("one more query", "document " * 33),
]


def run(python, root, args, *, capture=False):
    environment = dict(os.environ, PYTHONPATH=str(root), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run([str(python), *args], cwd=root, env=environment, check=True,
                          stdout=subprocess.PIPE if capture else None, text=True).stdout


def create_data(python, root, work):
    run(python, root, ["-c", f"""
from pathlib import Path
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast
torch.set_num_threads(1)
torch.manual_seed(2026)
root = Path({str(work)!r})
for name, width in (("backbone", 12), ("aggregator", 8)):
    path = root / name
    path.mkdir()
    vocab = path / "vocab.txt"
    vocab.write_text("[PAD]\\n[UNK]\\n[CLS]\\n[SEP]\\n[MASK]\\nshort\\nquery\\ndocument\\none\\nmore\\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), model_max_length=48)
    tokenizer.save_pretrained(path)
    BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=width, num_attention_heads=2,
                        num_hidden_layers=1, intermediate_size=2 * width,
                        max_position_embeddings=48)).save_pretrained(path)
"""])
    (work / "data.tsv").write_text(
        "query\tq1\tshort query\nquery\tq2\tone more query\n"
        "doc\td1\tshort document\ndoc\td2\t" + "document " * 33 + "\n"
    )
    (work / "qrels").write_text("q1 0 d1 1\nq2 0 d2 1\n")
    (work / "pairs").write_text("q1 d1\nq1 d2\nq2 d1\nq2 d2\n")
    (work / "run").write_text("q1 Q0 d1 1 1.0 tiny\nq2 Q0 d2 1 1.0 tiny\n")


def train(python, root, work, ranker, init=None):
    output = work / f"{ranker}-{'new' if init else 'old'}"
    config = {
        "model_name": ranker,
        "max_query_len": 5, "max_doc_len": 35,
        "init_bert_lr": 0.0001, "batch_size": 2, "backprop_batch_size": 2,
        "epoch_qty": 1, "valid_type": "never", "neg_qty_per_query": 1, "device_name": "cpu",
    }
    config.update(_MODELS[ranker])
    if init:
        config["init_model"] = str(init)
    else:
        config["model.bert_flavor"] = str(work / "backbone")
        if ranker == "parade_transf_pretr":
            config["model.bert_aggreg_flavor"] = str(work / "aggregator")
    config_path = output.with_suffix(".json")
    config_path.write_text(json.dumps(config))
    run(python, root, [
        "scripts/train_nn/train_model.py", "--json_conf", str(config_path), "--model_out_dir", str(output),
        "--datafiles", str(work / "data.tsv"), "--qrels", str(work / "qrels"),
        "--train_pairs", str(work / "pairs"), "--valid_run", str(work / "run"),
    ])
    checkpoint = output / "model.0"
    if not checkpoint.is_file():
        raise RuntimeError(f"Training did not write {checkpoint}")
    return checkpoint


def score(python, root, checkpoint):
    program = f"CHECKPOINT = {str(checkpoint)!r}\nPAIRS = {_PROBES!r}\n" + _SCORE
    output = run(python, root, ["-c", program], capture=True)
    return json.loads(next(line.split(" ", 1)[1] for line in output.splitlines()
                           if line.startswith("MIGRATION_SCORES ")))


def compare(old, new, checkpoint, description):
    expected = score(*old, checkpoint)
    actual = score(*new, checkpoint)
    if len(expected) != len(_PROBES) + 1 or len(actual) != len(expected):
        raise AssertionError(f"{description}: unexpected score counts")
    maximum = 0.0
    for index, (baseline, migrated) in enumerate(zip(expected, actual)):
        error = abs(baseline - migrated)
        if not all(map(math.isfinite, (baseline, migrated))) or error > 1e-5 + 1e-4 * abs(baseline):
            raise AssertionError(f"{description}: score {index}: old={baseline}, new={migrated}")
        maximum = max(maximum, error)
    print(f"{description}: maximum absolute score error {maximum:.9g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-checkout", type=Path, required=True)
    parser.add_argument("--new-checkout", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--old-python", type=Path, required=True)
    parser.add_argument("--new-python", type=Path, required=True)
    args = parser.parse_args()
    # Preserve the venv interpreter symlinks rather than resolving them.
    old = (args.old_python.absolute(), args.old_checkout.resolve())
    new = (args.new_python.absolute(), args.new_checkout.resolve())
    run(*old, ["-c", "from importlib.util import find_spec; assert find_spec('flexneucore') is None"])
    run(*new, ["-c", """
from flexneuart.models import model_registry
from flexneucore.models.vanilla_bert_standard import VanillaBertStandard
assert model_registry.registered['vanilla_bert_stand'] is VanillaBertStandard
"""])
    with tempfile.TemporaryDirectory(prefix="flexneucore-migration-") as temporary:
        work = Path(temporary)
        create_data(*old, work)
        colbert = work / "legacy-colbert-config"
        run(*old, ["-c", f"""
import torch
from flexneuart.models.colbert.config.config import ColBERTConfig
torch.save(ColBERTConfig(dim=17), {str(colbert)!r})
"""])
        run(*new, ["-c", f"""
import torch
from flexneucore.models.colbert.config.config import ColBERTConfig
config = torch.load({str(colbert)!r}, weights_only=False)
assert type(config) is ColBERTConfig and config.dim == 17
"""])
        for ranker in _MODELS:
            legacy_checkpoint = train(*old, work, ranker)
            compare(old, new, legacy_checkpoint, f"{ranker} old -> new")
            migrated_checkpoint = train(*new, work, ranker, init=legacy_checkpoint)
            compare(old, new, migrated_checkpoint, f"{ranker} new -> old")


if __name__ == "__main__":
    main()
