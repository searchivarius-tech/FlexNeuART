"""Run one experiment and cache its compressed TREC output."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def relative_name(value):
    # These values also pass through the experiment runner's shell commands.
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", value) or any(
        part in (".", "..") for part in value.split("/")
    ):
        raise ValueError(f"Expected a relative experiment or collection name: {value!r}")
    return value


def positive(value):
    number = int(value)
    if number < 1:
        raise ValueError(f"Expected a positive integer: {value!r}")
    return number


def select_entry(path, selection, test_set):
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError(f"Expected a JSON array of experiment entries in {path}")
    if selection is not None:
        entries = [entry for entry in entries if entry.get("experSubdir") == selection]
    if len(entries) != 1:
        raise ValueError("Select exactly one descriptor entry using --exper-subdir")
    entry = entries[0]
    if not isinstance(entry.get("experSubdir"), str):
        raise ValueError("Selected entry requires a string experSubdir")
    if entry.get("trainOnly") in (True, "1"):
        raise ValueError("A trainOnly entry cannot produce a test run")
    if entry.get("testPart") and entry["testPart"] != test_set:
        raise ValueError(f"Descriptor testPart conflicts with requested test set {test_set}")
    return entry


def run_experiment(args, entry, depths):
    with tempfile.TemporaryDirectory() as tmp:
        descriptor = Path(tmp).resolve() / "selected.json"
        descriptor.write_text(json.dumps([entry]), encoding="utf-8")
        cmd = ["./exper/run_experiments.sh", args.collection, str(descriptor),
               "-test_part", args.test_set, "-no_separate_shell",
               "-test_cand_qty_list", ",".join(map(str, depths))]
        for key in ("model1_subdir", "train_part", "thread_qty", "max_num_query_test"):
            value = getattr(args, key)
            if value is not None:
                cmd.extend(["-" + key, str(value)])
        if args.skip_eval or args.test_set == "train":
            cmd.append("-skip_eval")
        if args.rerun:
            cmd.append("-clean")
        subprocess.run(cmd, check=True)


def cache(args):
    root = (Path(os.environ["COLLECT_ROOT"]) / args.collection).resolve(strict=True)
    entry = select_entry(root / args.descriptor, args.exper_subdir, args.test_set)
    name = Path(relative_name(entry["experSubdir"]))
    results = root / os.environ["EXPER_SUBDIR"] / args.test_set
    experiment = results / name
    if experiment.resolve() != experiment:
        raise ValueError(f"Experiment output traverses a symlink: {experiment}")
    source = experiment / os.environ["TRECRUNS_SUBDIR"]
    destination = (root / args.dst_dir if args.dst_dir else
                   root / os.environ["DERIVED_DATA_SUBDIR"] / "trec_runs_cached" /
                   (args.cache_subdir or name.name) / args.test_set).resolve()
    if destination == experiment or experiment in destination.parents:
        raise ValueError(f"Cache destination is inside experiment output: {destination}")
    depths = list(dict.fromkeys(positive(v) for v in args.test_cand_qty_list.split(",")))
    print(f"Experiment: {name}\nSource: {source}\nCache: {destination}\nDepths: {depths}", flush=True)

    # Serialize wrappers operating on this partition, including cleanup and copy.
    results.mkdir(parents=True, exist_ok=True)
    lock = os.open(results, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.reuse:
            if experiment.exists() and not args.rerun:
                raise ValueError(f"{experiment} exists. Specify --reuse or --rerun.")
            run_experiment(args, entry, depths)
        names = [f"run_{depth}.bz2" for depth in depths]
        for filename in names:
            if not (source / filename).is_file():
                raise ValueError(f"Missing requested run: {source / filename}")
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            for filename in names:
                staged = Path(tmp) / filename
                shutil.copyfile(source / filename, staged)
                subprocess.run(["bzip2", "-t", str(staged)], check=True)
            for filename in names:
                (Path(tmp) / filename).replace(destination / filename)
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="exper/cache_runs.sh")
    parser.add_argument("collection", type=relative_name)
    parser.add_argument("descriptor", type=Path)
    parser.add_argument("test_set", type=relative_name)
    parser.add_argument("--exper-subdir", help="select an exact descriptor experSubdir")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--cache-subdir", type=relative_name, help="default: last component of experSubdir")
    dest.add_argument("--dst-dir", help="entire cache destination, absolute or collection-relative")
    repeat = parser.add_mutually_exclusive_group()
    repeat.add_argument("--reuse", action="store_true", help="copy existing runs without running retrieval")
    repeat.add_argument("--rerun", action="store_true", help="clean and regenerate selected experiment output")
    parser.add_argument("-test_cand_qty_list", default="100", help="comma-separated depths (default: 100)")
    parser.add_argument("-model1_subdir", type=relative_name)
    parser.add_argument("-train_part", type=relative_name)
    parser.add_argument("-thread_qty", type=positive)
    parser.add_argument("-max_num_query_test", type=positive)
    parser.add_argument("-skip_eval", action="store_true")
    args = parser.parse_args()
    try:
        cache(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
