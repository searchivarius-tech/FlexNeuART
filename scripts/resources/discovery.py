"""Discover resources by FlexNeuART's filenames and directory conventions."""

from collections import defaultdict
from itertools import islice
import json
import os
from pathlib import Path
import re
import sys

import yaml

from flexneuart import config as cfg
from . import collection, formats


SUFFIXES = ("", ".gz", ".bz2")
GROUPS = (
    "Native input partitions",
    "Cached TREC runs",
    "CEDR training text and pairs as well as validation runs",
    "SentenceBERT triplets",
    "Bitext",
    "Model 1",
    "Neural models",
    "Feature models",
    "Experiment configs",
    "Lucene indexes",
    "Curated resources",
)
CEDR_FILES = (
    ("data_query.tsv", "training_text", "queries", "export"),
    ("data_docs.tsv", "training_text", "documents", "export"),
    ("train_pairs.tsv", "training_pairs", "pairs", "train"),
    ("qrels.txt", "qrels", "qrels", "export"),
    ("test_run.txt", "runs", "candidates", "dev"),
)


def under(path, parent):
    return path == parent or parent in path.parents


def identifier(value):
    return collection.slug(re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_-"))


def variants(directory, name, available, extensions=SUFFIXES):
    matches = [directory / (name + suffix) for suffix in extensions if name + suffix in available]
    if len(matches) > 1:
        raise ValueError(f"Competing variants for {directory / name}: {', '.join(p.name for p in matches)}")
    return matches[0] if matches else None


def group_for(item):
    kind = item["kind"]
    if kind in ("queries", "documents") or (kind == "qrels" and under(Path(item["source"]), Path("input_data"))):
        return GROUPS[0]
    if kind == "runs" and under(Path(item["source"]), Path("derived_data/trec_runs_cached")):
        return GROUPS[1]
    if kind in ("training_text", "training_pairs"):
        return GROUPS[2]
    if kind in ("qrels", "runs"):
        return GROUPS[2] if Path(item["source"]).name.split(".")[0] in ("qrels", "test_run") else GROUPS[-1]
    return GROUPS[3 + ("training_triples", "bitext", "model1", "neural_model",
                       "feature_model", "experiment_config", "lucene_index").index(kind)]


def add_command(commands):
    parser = commands.add_parser("discover", help="draft a publishing spec from collection files")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--collection")
    parser.add_argument("--base-spec", type=Path)
    parser.add_argument("--exclude-path", action="append", default=[])
    for option in ("query", "document"):
        parser.add_argument(f"--{option}-fields", nargs="*", default="*", metavar="FIELD",
                            help="fields to publish (default: all, empty list: ID only)")
    parser.set_defaults(action=discover)


def discover(args):
    root = args.root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Expected a collection directory: {root}")
    output = args.output or root / "publish-spec.yaml"
    if output.exists():
        raise ValueError(f"Publishing spec already exists: {output}")
    name = collection.slug(args.collection or root.name)
    excluded = [Path("results"), *(collection.relative(value) for value in args.exclude_path)]
    base = collection.read_yaml(args.base_spec)["resources"] if args.base_spec else []
    grouped, diagnostics = inventory(root, base, excluded, args.query_fields, args.document_fields)
    validate(root, [item for group in GROUPS for item in grouped[group]])

    with output.open("x", encoding=cfg.DEFAULT_ENCODING) as stream:
        stream.write("# FlexNeuART publishing spec. Review before running prepare.\n")
        stream.write(yaml.safe_dump({"collection": name}, sort_keys=False))
        if not any(grouped.values()):
            stream.write("resources: []\n")
        else:
            stream.write("resources:\n")
            for group in GROUPS:
                if grouped[group]:
                    stream.write(f"  # {group}\n")
                    for line in yaml.safe_dump(grouped[group], sort_keys=False, allow_unicode=True).splitlines():
                        stream.write(f"  {line}\n")
    print(output)
    for message in sorted(set(diagnostics)):
        print(message, file=sys.stderr)


def inventory(root, base, excluded, query_fields, document_fields):
    def blocked(path):
        return any(under(path, prefix) for prefix in excluded)

    def local(path):
        path = (root / path).resolve()
        return path.relative_to(root) if under(path, root) else path

    def key(item):
        source = local(item["source"]) if "source" in item else None
        return item["kind"], source, item.get("field"), (
            collection.resource_id(item) if item["kind"] == "training_triples" else None)

    entries = {}
    diagnostics = []
    for item in base:
        sources = [item["source"]] if "source" in item else [
            *item["datafiles"], item["qrels"], item["train_pairs"]]
        if any(blocked(local(path)) for path in sources) or blocked(Path(item["target"])):
            continue
        if item["kind"] == "bitext" and any(
            blocked(local(item["source"]) / file) for file in formats.bitext_names(item["field"])
        ):
            continue
        if item["kind"] == "training_triples" and (
            not all((root / source).is_file() for source in sources)
            or not all(field in item.get("sampling", {}) for field in ("epochs", "negatives", "seed"))
        ):
            diagnostics.append(f"Incomplete SentenceBERT recipe: {item['name']}")
            continue
        if key(item) in entries:
            raise ValueError(f"Duplicate base resource source: {key(item)}")
        entries[key(item)] = item.copy()

    base_dirs = [(item["kind"], local(item["source"])) for item in entries.values()
                 if item["kind"] in collection.R2_KINDS and (root / item["source"]).is_dir()]

    def add(kind, name, split, path, **extra):
        path = path.relative_to(root)
        if blocked(path) or any(kind == parent_kind and parent in path.parents
                                for parent_kind, parent in base_dirs):
            return
        item = {"kind": kind, "name": identifier(name), "split": identifier(split),
                "source": path.as_posix(), "target": path.as_posix()}
        if kind in collection.HF_KINDS:
            item["configuration"] = item["name"]
        else:
            item["version"] = "v1"
        item.update(extra)
        entries.setdefault(key(item), item)

    def valid(path, kind):
        if path is None or blocked(path.relative_to(root)):
            return False
        try:
            if kind in ("queries", "documents"):
                sample = list(islice(formats.read_rows(path), 8))
                if not sample or not all(row.get(cfg.DOCID_FIELD) and
                                         isinstance(row[cfg.DOCID_FIELD], str) for row in sample):
                    raise ValueError(f"expected nonempty {cfg.DOCID_FIELD} IDs")
            else:
                next(formats.tabular_rows(path, kind))
        except (StopIteration, AttributeError, OSError, ValueError) as error:
            diagnostics.append(f"Review {path.relative_to(root)}: {error or 'empty file'}")
            return False
        return True

    for partition in sorted((root / "input_data").glob("*")):
        if not partition.is_dir() or blocked(partition.relative_to(root)):
            continue
        available = {path.name for path in partition.iterdir()
                     if path.is_file() and not blocked(path.relative_to(root))}
        for kind, filename, name in (("queries", cfg.QUESTION_FILE_JSON, "questions"),
                                     ("documents", cfg.ANSWER_FILE_JSON, "passages"),
                                     ("qrels", cfg.QREL_FILE, "judgments")):
            path = variants(partition, filename, available)
            if valid(path, kind):
                add(kind, name, partition.name, path)

    config_roots = [path for path in sorted(root.iterdir())
                    if path.is_dir() and (path.name == "model_conf"
                                         or re.fullmatch(r"exper_desc(?:[._-].+)?", path.name))]
    for path in config_roots:
        if any(path.rglob("*.json")):
            add("experiment_config", path.name, "default", path)
    lucene = root / "lucene_index"
    if lucene.exists() and not blocked(Path("lucene_index")):
        try:
            collection.lucene_files(lucene)
        except ValueError as error:
            diagnostics.append(str(error))
        else:
            add("lucene_index", "lucene_index", "default", lucene)

    derived = root / "derived_data"
    cached = Path("trec_runs_cached")
    model_root = Path("ir_models")
    references = set()
    feature_refs = set()
    for tree in config_roots:
        if blocked(tree.relative_to(root)):
            continue
        for path in sorted(tree.rglob("*.json")):
            if blocked(path.relative_to(root)):
                continue
            try:
                config = json.loads(path.read_text(encoding=cfg.DEFAULT_ENCODING))
            except (OSError, ValueError) as error:
                diagnostics.append(f"Review config {path.relative_to(root)}: {error}")
                continue
            for field, value in strings(config):
                if "model" not in field.lower() or not value or len(value) > 4096:
                    continue
                candidate = (root / value).resolve()
                if root not in candidate.parents or blocked(candidate.relative_to(root)):
                    continue
                if field in ("modelFinal", "modelInterm") and candidate.is_file():
                    feature_refs.add(candidate)
                elif candidate.is_file() or (candidate / "config.json").is_file():
                    references.add(candidate)

    model_dirs = set()
    for directory, dirs, files in os.walk(derived):
        path = Path(directory)
        dirs[:] = sorted(d for d in dirs if not blocked((path / d).relative_to(root)))
        files = sorted(f for f in files if (path / f).is_file() and not blocked((path / f).relative_to(root)))
        loc = path.relative_to(derived)
        if len(loc.parts) == 3 and loc.parts[0] == str(cached):
            run_suffixes = SUFFIXES + tuple(".txt" + suffix for suffix in SUFFIXES)
            depths = sorted({match[1] for file in files
                             if (match := re.fullmatch(r"run_([0-9]+)(?:\.txt)?(?:\.gz|\.bz2)?", file))})
            for depth in depths:
                run = variants(path, f"run_{depth}", files, run_suffixes)
                if valid(run, "runs"):
                    add("runs", f"{loc.parts[1]}_{depth}", loc.name, run)

        if set(files).intersection(name + suffix for name, *_ in CEDR_FILES[:3] for suffix in SUFFIXES):
            label = f"cedr_{loc.name}" if loc.parent == Path("cedr_train") else f"cedr_{loc.as_posix()}"
            available = {}
            for filename, kind, role, split in CEDR_FILES:
                source = variants(path, filename, files)
                if valid(source, kind):
                    available[role] = source.relative_to(root).as_posix()
                    add(kind, f"{label}_{role}", split, source)
            if all(role in available for role in ("queries", "documents", "pairs", "qrels")):
                if not any(item["kind"] == "training_triples" and item["train_pairs"] == available["pairs"]
                           for item in entries.values()):
                    diagnostics.append(f"SentenceBERT recipe needed: {path.relative_to(root)}")

        for field in sorted({file[len(prefix):] for file in files
                             for prefix in (cfg.BITEXT_ANSWER_PREFIX, cfg.BITEXT_QUESTION_PREFIX)
                             if file.startswith(prefix) and len(file) > len(prefix)}):
            pair = formats.bitext_names(field)
            try:
                if not all(file in files for file in pair):
                    raise ValueError("unmatched bitext")
                if not sum(1 for _ in formats.bitext_rows(*(path / file for file in pair))):
                    raise ValueError("empty bitext")
                add("bitext", f"{loc.name}_{field}", "default", path, field=field)
            except (OSError, ValueError) as error:
                diagnostics.append(f"Review bitext {path.relative_to(root)}/{field}: {error}")

        vocabularies = [any(re.fullmatch(rf"{part}\.vcb(?:\.gz|\.bz2)?", f) for f in files)
                        for part in ("source", "target")]
        tables = any(re.fullmatch(r"output\.t1\.\d+(?:\.bin|\.gz|\.bz2)?", f) for f in files)
        if any(vocabularies) or tables:
            if all(vocabularies) and tables:
                add("model1", loc.as_posix(), "default", path)
            else:
                diagnostics.append(f"Incomplete Model 1 directory: {path.relative_to(root)}")

        if under(loc, model_root):
            if "config.json" in files and any(re.fullmatch(r"(?:model.*\.safetensors|pytorch_model.*\.bin)", f)
                                              for f in files):
                model_dirs.add(path)
            for file in files:
                if file == "model.best":
                    references.add(path / file)
                elif file.endswith((".pt", ".pth", ".ckpt", ".safetensors", ".bin")):
                    if path not in model_dirs:
                        diagnostics.append(f"Review checkpoint: {(path / file).relative_to(root)}")

    for path in sorted(model_dirs | references):
        if path not in feature_refs and not any(parent in model_dirs for parent in path.parents):
            add("neural_model", path.relative_to(root).as_posix(), "default", path)
    for tree in config_roots:
        if blocked(tree.relative_to(root)):
            continue
        for path in sorted(tree.rglob("*.model")):
            if path.is_file() and not blocked(path.relative_to(root)):
                with path.open("rb") as stream:
                    if "models" in path.relative_to(tree).parts or stream.read(512).startswith(b"##"):
                        feature_refs.add(path)
    for path in sorted(feature_refs):
        add("feature_model", path.relative_to(root).as_posix(), "default", path)

    for candidate in ("derived_data/embeddings", "forward_index"):
        path = Path(candidate)
        if (root / path).exists() and not blocked(path):
            diagnostics.append(f"Unsupported resource directory: {path}")
    for partition in sorted((root / "input_data").glob("*")):
        for filename in (cfg.QUESTION_FILE_BIN, cfg.ANSWER_FILE_BIN):
            path = (partition / filename).relative_to(root)
            if (root / path).is_file() and not blocked(path):
                diagnostics.append(f"Unsupported binary companion: {path}")

    grouped = defaultdict(list)
    for item in entries.values():
        kind = item["kind"]
        if kind in ("queries", "documents"):
            item["fields"] = query_fields if kind == "queries" else document_fields
        if kind in collection.R2_KINDS and (root / item["source"]).is_dir():
            source = local(item["source"])
            omit = {prefix.relative_to(source) for prefix in excluded if source in prefix.parents}
            if kind == "experiment_config":
                omit.update(local(other["source"]).relative_to(source)
                            for other in entries.values() if other.get("source")
                            and source in local(other["source"]).parents)
            if omit:
                item["exclude"] = sorted(set(item.get("exclude", [])) | {path.as_posix() for path in omit})
        grouped[group_for(item)].append(item)
    for entries in grouped.values():
        entries.sort(key=lambda item: (item.get("source", ""), collection.resource_id(item)))
    return grouped, diagnostics


def strings(value, field=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from strings(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child, field)
    elif isinstance(value, str):
        yield field, value


def validate(root, items):
    resources = {}
    configs = set()
    for item in items:
        identity = collection.resource_id(item)
        kind = item["kind"]
        target = collection.relative(item["target"])
        if identity in resources:
            raise ValueError(f"Duplicate resource: {identity}")
        if kind in collection.HF_KINDS:
            pair = collection.slug(item["configuration"]), item["split"]
            if pair in configs:
                raise ValueError(f"Duplicate Hub configuration and split: {pair}")
            configs.add(pair)
        if kind == "bitext":
            source = root / item["source"]
            filenames = formats.bitext_names(item["field"])
            if not all((source / name).is_file() for name in filenames):
                raise ValueError(f"Missing bitext files in {source}")
            paths = [target / name for name in filenames]
        elif kind == "training_triples":
            sampling = item["sampling"]
            epochs, negatives, seed = (sampling[key] for key in ("epochs", "negatives", "seed"))
            if (any(type(value) is not int for value in (epochs, negatives, seed))
                    or min(epochs, negatives) < 1 or not 0 <= seed < 2**32):
                raise ValueError(f"Invalid sampling settings for {identity}")
            for path in [*item["datafiles"], item["train_pairs"], item["qrels"]]:
                if not (root / path).is_file():
                    raise ValueError(f"Missing triplet input: {path}")
            paths = [target]
        else:
            if not (root / item["source"]).exists():
                raise ValueError(f"Missing resource source: {item['source']}")
            if kind in collection.R2_KINDS:
                collection.slug(item["version"])
                paths = [path for _, path in collection.r2_paths(item, root)]
            else:
                paths = [target]
        if kind == "bitext":
            files = [{"targets": dict(zip(formats.BITEXT_COLUMNS, map(str, paths)))}]
        else:
            files = [{"target": str(path)} for path in paths]
        resources[identity] = {"kind": kind, "target": str(target), "files": files}
    collection.check_local_targets(resources)
