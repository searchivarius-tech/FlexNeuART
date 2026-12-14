"""Compare restored resources against their original FlexNeuART collection."""

import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

from flexneuart.config import DOCID_FIELD

from . import collection, formats


def digest(row):
    data = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).digest()


def compare_subset(source, restored, columns, kind, require_all):
    fields = (set(columns) - {formats.HF_ID_FIELDS[kind]}) | {DOCID_FIELD}
    expected = {}
    for row in formats.read_rows(restored):
        native_id = row.get(DOCID_FIELD)
        if not isinstance(native_id, str) or not native_id or native_id in expected:
            raise ValueError(f"Missing, invalid, or duplicate {DOCID_FIELD} in {restored}: {native_id!r}")
        if set(row) - fields:
            raise ValueError(f"Unexpected fields for {native_id!r}: {sorted(set(row) - fields)}")
        expected[native_id] = digest(row)
    if not expected:
        raise ValueError(f"No restored records in {restored}")
    restored_count = len(expected)
    original_count = 0
    for original_count, row in enumerate(formats.read_rows(source), 1):
        native_id = row.get(DOCID_FIELD)
        if native_id not in expected:
            continue
        projected = {key: value for key, value in row.items() if key in fields}
        if digest(projected) != expected.pop(native_id):
            raise ValueError(f"Restored fields or values differ for {DOCID_FIELD} {native_id!r}")
    if expected:
        raise ValueError(f"{len(expected)} restored IDs are absent from {source}; first: {next(iter(expected))!r}")
    if require_all and original_count != restored_count:
        raise ValueError(f"Expected every source record, found {restored_count}/{original_count}")
    return f"{restored_count}/{original_count} records"


def compare_rows(original, restored):
    missing = object()
    count = 0
    for count, (left, right) in enumerate(zip_longest(original, restored, fillvalue=missing), 1):
        if left != right:
            raise ValueError(f"Records differ at row {count}")
    return f"{count} records"


def compare_resource(resource, spec, original, restored, require_all):
    kind = resource["kind"]
    files = resource["files"]
    if resource["backend"] == "r2":
        for file in files:
            path = collection.relative(file["target"])
            source = original / path
            if spec:
                root = original / spec["source"]
                source = root / path.relative_to(spec["target"]) if root.is_dir() else root
            collection.check_contents(source, file["sha256"])
            collection.check_contents(restored / path, file["sha256"])
        return f"{len(files)} byte-identical files"

    file, = files
    targets = collection.local_paths(resource, file)
    source = original / (spec["source"] if spec and "source" in spec else targets[0])
    if kind == "bitext":
        paths = ([source / name for name in formats.bitext_names(spec["field"])] if spec
                 else [original / path for path in targets])
        return compare_rows(formats.bitext_rows(*paths),
                            formats.bitext_rows(*(restored / path for path in targets)))
    result = restored / targets[0]
    if kind in formats.HF_ID_FIELDS:
        return compare_subset(source, result, file["fields"], kind, require_all)
    if kind == "training_triples":
        if spec is None:
            raise ValueError("Use --spec to compare generated training triplets")
        sampling = spec["sampling"]
        rows = formats.triplet_rows(original, spec, sampling["epochs"], sampling["negatives"], sampling["seed"])
        return compare_rows(rows, formats.read_rows(result))
    return compare_rows(formats.tabular_rows(source, kind), formats.tabular_rows(result, kind))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path, help="local registry checkout used for restore")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--restored", required=True, type=Path)
    parser.add_argument("--spec", type=Path, help="publishing spec for custom source paths or generated triplets")
    parser.add_argument("--resource", action="append", help="resource ID, repeatable (default: all)")
    parser.add_argument("--require-all-records", action="store_true",
                        help="require all original query and document IDs to be restored")
    args = parser.parse_args(argv)
    try:
        for label, path in (("original", args.original), ("restored", args.restored)):
            if not path.is_dir():
                raise ValueError(f"{label} collection directory does not exist or is not a directory: {path}")
        resources = collection.registry_resources(args.registry, args.collection)
        specs = ({collection.resource_id(item): item for item in collection.read_yaml(args.spec)["resources"]}
                 if args.spec else {})
        if args.resource:
            resources = {name: resources[name] for name in args.resource}
    except (ValueError, OSError, KeyError) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        return 1

    failures = 0
    for name, resource in resources.items():
        try:
            result = compare_resource(resource, specs.get(name), args.original, args.restored,
                                      args.require_all_records)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            print(f"FAIL {name}: {error}", file=sys.stderr)
            failures += 1
        else:
            print(f"OK {name}: {result}")
    print(f"{len(resources) - failures}/{len(resources)} resources matched.")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
