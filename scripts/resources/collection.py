"""Prepare, publish, and download FlexNeuART collection resources."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

from flexneuart.config import (
    DEFAULT_ENCODING, DEFAULT_R2_BUCKET, DEFAULT_R2_ENDPOINT, DEFAULT_R2_PUBLIC_BASE_URL,
    DEFAULT_REGISTRY_URL,
)

from . import formats, storage


HF_KINDS = {
    "documents", "queries", "qrels", "runs", "training_pairs", "training_text",
    "training_triples", "bitext",
}
R2_KINDS = {"model1", "neural_model", "feature_model", "experiment_config", "lucene_index"}
SCHEMA = 1


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding=DEFAULT_ENCODING))


def write_yaml(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_file(path) as temp:
        temp.write_text(yaml.safe_dump(value, sort_keys=False), encoding=DEFAULT_ENCODING)
        temp.replace(path)


@contextmanager
def temporary_file(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
    finally:
        if temp.exists():
            temp.unlink()


def slug(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Invalid resource, configuration, split, or version name: {value!r}")
    return value


def relative(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Expected a collection-relative path: {value!r}")
    return path


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_contents(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def resource_id(item):
    return "/".join((item["kind"], slug(item["name"]), slug(item["split"])))


def prepare_hf(item, root, payload):
    kind = item["kind"]
    name = slug(item["configuration"])
    split = slug(item["split"])
    target = relative(item["target"])
    path = Path("data", name, split + ".jsonl.gz")
    dest = payload / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    provenance = {"target": target.as_posix()}
    if kind in ("queries", "documents"):
        fields = item["fields"]
        source = root / item["source"]
        if fields == "*":
            exported = set()
            rows = formats.all_projected_rows(source, kind, exported)
        elif isinstance(fields, list) and all(isinstance(field, str) for field in fields):
            columns = formats.projected_columns(kind, fields)
            rows = formats.projected_rows(source, columns)
            provenance["fields"] = columns
        else:
            raise ValueError("fields must be '*' or a list of field names")
    elif kind == "bitext":
        names = formats.bitext_names(item["field"])
        rows = formats.bitext_rows(*(root / item["source"] / filename for filename in names))
        provenance = {"targets": {key: (target / filename).as_posix()
                                  for key, filename in zip(formats.BITEXT_COLUMNS, names)}}
    elif kind == "training_triples":
        sampling = item["sampling"]
        epochs, negatives, seed = (sampling[key] for key in ("epochs", "negatives", "seed"))
        if any(type(value) is not int for value in (epochs, negatives, seed)):
            raise ValueError("Triplet epochs, negatives, and seed must be integers")
        if min(epochs, negatives) < 1 or not 0 <= seed < 2 ** 32:
            raise ValueError("Triplet epochs and negatives must be positive and seed must be in [0, 2**32)")
        rows = formats.triplet_rows(root, item, epochs, negatives, seed)
        provenance["sampling"] = sampling
    else:
        rows = formats.tabular_rows(root / item["source"], kind)
    formats.write_rows(dest, rows)
    if kind in ("queries", "documents") and fields == "*":
        provenance["fields"] = formats.projected_columns(kind, sorted(exported))
    return {"configuration": name, "split": split, "file": path.as_posix(),
            "sha256": checksum(dest), **provenance}


def lucene_files(directory):
    if not directory.is_dir():
        raise ValueError(f"Expected a Lucene index directory: {directory}")
    files = sorted(path for path in directory.iterdir() if path.name != "write.lock")
    if not any(re.fullmatch(r"segments_[0-9a-z]+", path.name) for path in files):
        raise ValueError(f"No Lucene commit file in {directory}")
    if any(path.is_symlink() or not path.is_file() for path in files):
        raise ValueError(f"Expected a flat Lucene index containing regular files: {directory}")
    return files


def r2_paths(item, root):
    source = root / item["source"]
    target = relative(item["target"])
    excluded = [relative(path) for path in item.get("exclude", [])]
    if item["kind"] == "lucene_index":
        if any(path != Path("write.lock") for path in excluded):
            raise ValueError("Lucene indexes must include every index file")
        return [(path, target / path.name) for path in lucene_files(source)]
    if not source.is_dir():
        if not source.is_file():
            raise ValueError(f"No files to publish at {source}")
        return [(source, target)]

    files = []
    for path in sorted(source.rglob("*")):
        local = path.relative_to(source)
        if path.is_file() and not any(prefix == local or prefix in local.parents for prefix in excluded):
            files.append((path, target / local))
    if not files:
        raise ValueError(f"No files selected at {source}")
    return files


def prepare_r2(item, root, payload, collection):
    version = slug(item["version"])
    identity = resource_id(item)
    result = []
    for path, local_path in r2_paths(item, root):
        # The bundle path isolates each resource. The target keeps its native path
        # under the collection, even when a different directory was used as the source.
        staged = Path(identity, local_path)
        destination = payload / staged
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        digest = checksum(destination)
        # Hash the staged copy so the key identifies the bytes that will be uploaded.
        # Changing a file produces a different key even if the version label is reused.
        key = f"{collection}/{identity}/{version}/{digest}/{local_path.as_posix()}"
        result.append({"file": staged.as_posix(), "target": local_path.as_posix(),
                       "key": key, "sha256": digest})
    return result


def prepare(args):
    spec = read_yaml(args.spec)
    collection = slug(spec["collection"])
    if args.bundle.exists():
        raise ValueError(f"Bundle already exists: {args.bundle}")
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as directory:
        bundle = Path(directory) / "bundle"
        bundle.mkdir()
        resources = {}
        configs = set()
        for item in spec["resources"]:
            kind = item["kind"]
            identity = resource_id(item)
            if identity in resources:
                raise ValueError(f"Duplicate resource: {identity}")
            if kind in HF_KINDS:
                pair = item["configuration"], item["split"]
                if pair in configs:
                    raise ValueError(f"Duplicate Hub configuration and split: {pair}")
                configs.add(pair)
                files = [prepare_hf(item, args.root, bundle / "hub")]
                backend = "huggingface"
            elif kind in R2_KINDS:
                files = prepare_r2(item, args.root, bundle / "r2", collection)
                backend = "r2"
            else:
                raise ValueError(f"Unknown resource kind: {kind}")
            resources[identity] = {"kind": kind, "backend": backend, "files": files}
            if kind == "lucene_index":
                resources[identity]["target"] = relative(item["target"]).as_posix()
        check_local_targets(resources)
        if not resources:
            raise ValueError("Specify at least one resource")
        hub_files = [file for resource in resources.values() if resource["backend"] == "huggingface"
                     for file in resource["files"]]
        if hub_files:
            (bundle / "hub" / "README.md").write_text(storage.dataset_readme(hub_files), encoding=DEFAULT_ENCODING)
        write_yaml(bundle / "prepared.yaml", {"schema": SCHEMA, "collection": collection,
                                              "resources": resources})
        bundle.rename(args.bundle)
    print(f"Prepared {len(resources)} resources in {args.bundle}")


def read_versioned(path, default=None):
    data = read_yaml(path) if path.exists() or default is None else default
    if data["schema"] != SCHEMA:
        raise ValueError(f"Unsupported schema in {path}: {data['schema']}")
    return data


def local_paths(resource, file):
    if resource.get("kind") == "bitext":
        return [relative(file["targets"][key]) for key in formats.BITEXT_COLUMNS]
    return [relative(file["target"])]


def check_local_targets(resources):
    owners = {}
    index_targets = {}
    for resource_id, resource in resources.items():
        index = None
        if resource.get("kind") == "lucene_index":
            index = relative(resource["target"])
            if index in index_targets:
                raise ValueError(f"Multiple Lucene indexes use {index}")
            index_targets[index] = resource_id
        for file in resource["files"]:
            for path in local_paths(resource, file):
                if index is not None and path.parent != index:
                    raise ValueError(f"Lucene index file must be directly under {index}: {path}")
                if path in owners:
                    raise ValueError(f"Local path {path} is used by {owners[path]} and {resource_id}")
                owners[path] = resource_id

    for path, resource_id in owners.items():
        for index, index_owner in index_targets.items():
            if resource_id != index_owner and (path == index or index in path.parents or path in index.parents):
                raise ValueError(f"Local path {path} for {resource_id} overlaps Lucene index {index}")
        for parent in path.parents:
            if parent in owners:
                raise ValueError(
                    f"Local path {parent} for {owners[parent]} is a parent of {path} for {resource_id}"
                )


def publish(args):
    is_hub = args.backend == "huggingface"
    if is_hub and not args.revision:
        if not args.readme.is_file():
            raise ValueError(f"Expected a README file: {args.readme}")
        try:
            readme_body = args.readme.read_text(encoding=DEFAULT_ENCODING)
        except UnicodeDecodeError as error:
            raise ValueError(f"README is not valid UTF-8: {args.readme}") from error

    bundle = read_versioned(args.bundle / "prepared.yaml")
    collection = slug(bundle["collection"])
    resources = {key: item for key, item in bundle["resources"].items()
                 if item["backend"] == args.backend}
    if not resources:
        raise ValueError(f"Bundle has no {args.backend} resources")
    payload = args.bundle / ("hub" if is_hub else "r2")
    files = [file for resource in resources.values() for file in resource["files"]]
    for file in files:
        check_contents(payload / relative(file["file"]), file["sha256"])

    catalog_path = args.registry / "datasets.yaml"
    # Serialize updates made by publishers using this checkout.
    directory = os.open(args.registry, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        catalog = read_versioned(catalog_path, {"schema": SCHEMA, "collections": {}})
        manifest_path = catalog["collections"].setdefault(collection, f"{collection}/collection.yaml")
        manifest_path = args.registry / relative(manifest_path)
        manifest = read_versioned(manifest_path, {"schema": SCHEMA, "collection": collection,
                                                 "resources": {}})
        if manifest["collection"] != collection:
            raise ValueError(f"Collection name mismatch in {manifest_path}")
        previous = manifest["resources"].copy()
        for identity in resources:
            if identity.startswith("experiment_config/"):
                suffix = identity.split("/", 1)[1]
                previous.pop(f"run_descriptor/{suffix}", None)
        prospective = {**previous, **resources}
        check_local_targets(prospective)
        if is_hub:
            if args.revision:
                # Register a bundle manually uploaded to an existing dataset.
                from huggingface_hub import HfApi

                revision = HfApi().dataset_info(args.repo, revision=args.revision).sha
                for file in files:
                    remote = {"repo": args.repo, "revision": revision, "file": file["file"]}
                    check_contents(Path(storage.download_hub(remote)), file["sha256"])
            else:
                revision = storage.push_hub(args.repo, files, payload, args.create, args.public,
                                            args.apply_prepared_card, readme_body)
            for file in files:
                file.update(repo=args.repo, revision=revision)
        else:
            prefix = getattr(args, "key_prefix", None)
            if prefix is not None:
                prefix = relative(prefix).as_posix()
            endpoint = args.endpoint.rstrip("/")
            # Uploads use the S3 endpoint and profile. Readers need the public HTTPS
            # address for this particular bucket, so resolve it before sending any files.
            public_url = args.public_base_url
            if public_url is None and (args.bucket, endpoint) == (DEFAULT_R2_BUCKET, DEFAULT_R2_ENDPOINT):
                public_url = DEFAULT_R2_PUBLIC_BASE_URL
            if not public_url:
                raise ValueError("Specify --public-base-url with the bucket's public HTTPS URL")
            public_url = storage.validate_public_base_url(public_url)
            client = storage.r2_client(endpoint, args.aws_profile)
            for file in files:
                # Apply the bucket prefix once and register the exact key sent to R2.
                # The bundle-relative filename is only needed on the publishing machine.
                key = f"{prefix}/{file['key']}" if prefix else file["key"]
                client.upload_file(str(payload / file["file"]), args.bucket, key)
                file.update(bucket=args.bucket, endpoint=endpoint, key=key, public_base_url=public_url)
                del file["file"]
        # Write the registry after all transfers succeed. A failed R2 upload can
        # leave objects in the bucket, but this run will not register a partial upload.
        manifest["resources"] = prospective
        write_yaml(manifest_path, manifest)
        if not catalog_path.exists() or read_yaml(catalog_path) != catalog:
            write_yaml(catalog_path, catalog)
    finally:
        os.close(directory)
    print(f"Registered {len(resources)} resources in {manifest_path}")


def install_bitext(outputs, targets, overwrite):
    # Serialize paired installs so a rollback cannot undo another download.
    directory = os.open(targets[0].parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        first, second = targets
        with ExitStack() as stack:
            backup = None
            if overwrite and os.path.lexists(first):
                backup = stack.enter_context(temporary_file(first))
                backup.unlink()
                os.link(first, backup, follow_symlinks=False)
            install = os.replace if overwrite else os.link
            install(outputs[0], first)
            try:
                install(outputs[1], second)
            except OSError:
                if backup is None:
                    first.unlink()
                else:
                    backup.replace(first)
                raise
    finally:
        os.close(directory)


def restore_lucene_index(resource, target, overwrite):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lucene-stage-", dir=target.parent) as directory:
        # A Lucene commit references a set of segment files. Verify the whole set
        # in a sibling directory while the current index is still in place.
        staged = Path(directory)
        for file in resource["files"]:
            output = staged / Path(file["target"]).name
            storage.download_r2(file, output)
            check_contents(output, file["sha256"])
        lucene_files(staged)

        parent_fd = os.open(target.parent, os.O_RDONLY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            backup = None
            if os.path.lexists(target):
                if not overwrite or target.is_symlink() or not target.is_dir():
                    raise ValueError(f"Cannot replace Lucene index destination: {target}")
                backup = Path(tempfile.mkdtemp(prefix=".lucene-backup-", dir=target.parent))
                # Move the old directory aside as a unit so stale segments cannot survive
                # an overwrite. Keep it available for rollback until the staged rename succeeds.
                target.rename(backup)
            try:
                staged.rename(target)
            except OSError:
                if backup is not None:
                    backup.rename(target)
                raise
            if backup is not None:
                shutil.rmtree(backup)
        finally:
            os.close(parent_fd)
    print(target)


def registry_resources(registry, collection):
    catalog = read_versioned(registry / "datasets.yaml")
    manifest = read_versioned(registry / relative(catalog["collections"][collection]))
    return manifest["resources"]


def download(args):
    if args.registry is not None:
        resources = registry_resources(args.registry, args.collection)
    else:
        with tempfile.TemporaryDirectory(prefix="flexneuart-registry-") as directory:
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--",
                            DEFAULT_REGISTRY_URL, directory], check=True)
            resources = registry_resources(Path(directory), args.collection)
    names = args.resource or list(resources)
    check_local_targets({name: resources[name] for name in names})
    # Plan the entire selection before transferring resource files. A missing
    # public URL or conflicting restore path can belong to the very last entry.
    jobs = []
    indexes = {}
    seen = set()
    root = (args.root / slug(args.collection)).resolve()
    for name in names:
        resource = resources[name]
        if resource["kind"] == "lucene_index":
            index = root / relative(resource["target"])
            if root not in index.resolve().parents or index.resolve() != index:
                raise ValueError(f"Invalid Lucene index destination: {index}")
            if os.path.lexists(index) and (not args.overwrite or not index.is_dir()):
                raise ValueError(f"Cannot replace Lucene index destination: {index}")
            indexes[name] = index
        for file in resource["files"]:
            if resource["backend"] == "r2":
                try:
                    storage.validate_public_base_url(file.get("public_base_url"))
                except ValueError as error:
                    raise ValueError(f"{name}, R2 key {file['key']!r}: {error}") from error
            targets = [root / path for path in local_paths(resource, file)]
            for target in targets:
                resolved = target.resolve()
                if root not in resolved.parents:
                    raise ValueError(f"Download target escapes collection root: {target}")
                if resolved in seen:
                    raise ValueError(f"Multiple selected resources write {target}")
                seen.add(resolved)
                if name in indexes:
                    if resolved.parent != indexes[name] or target.is_symlink():
                        raise ValueError(f"Invalid Lucene index file destination: {target}")
                    continue
                if os.path.lexists(target) and not args.overwrite:
                    raise ValueError(f"Download target already exists: {target}")
                if target.is_dir():
                    raise ValueError(f"Download target is a directory: {target}")
            jobs.append((resource, file, targets))

    # Replacing an index swaps the entire directory. An independent file job
    # must therefore have a destination outside that directory and its ancestors.
    for resource, _, targets in jobs:
        if resource["kind"] != "lucene_index":
            for target in targets:
                resolved = target.resolve()
                if any(index in resolved.parents or index == resolved or resolved in index.parents
                       for index in indexes.values()):
                    raise ValueError(f"Download target overlaps Lucene index: {target}")

    for name, index in indexes.items():
        restore_lucene_index(resources[name], index, args.overwrite)

    for resource, file, targets in jobs:
        if resource["kind"] == "lucene_index":
            continue
        with ExitStack() as stack:
            outputs = []
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                outputs.append(stack.enter_context(temporary_file(target)))
            if resource["backend"] == "huggingface":
                source = Path(storage.download_hub(file))
                check_contents(source, file["sha256"])
                if resource["kind"] == "bitext":
                    formats.restore_bitext(source, *outputs)
                    install_bitext(outputs, targets, args.overwrite)
                else:
                    formats.restore_jsonl(source, outputs[0], resource["kind"])
            elif resource["backend"] == "r2":
                # R2 stores native file bytes. Stream into the temporary sibling and
                # check its digest before making those bytes visible at the final path.
                storage.download_r2(file, outputs[0])
                check_contents(outputs[0], file["sha256"])
            else:
                raise ValueError(f"Unknown storage backend: {resource['backend']}")
            if len(targets) == 1:
                # Linking fails if another process created the destination after preflight.
                # With overwrite enabled, replace the old file in one filesystem operation.
                install = os.replace if args.overwrite else os.link
                install(outputs[0], targets[0])
        for target in targets:
            print(target)

    print(f"Restored collection: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from . import discovery

    discovery.add_command(commands)
    prep = commands.add_parser("prepare")
    prep.add_argument("--root", required=True, type=Path)
    prep.add_argument("--spec", required=True, type=Path)
    prep.add_argument("--bundle", required=True, type=Path)
    prep.set_defaults(action=prepare)
    hub = commands.add_parser("publish-hf")
    hub.add_argument("--repo", required=True)
    hub.add_argument("--readme", type=Path, metavar="PATH",
                     help="UTF-8 Markdown file for direct uploads (may be empty)")
    operation = hub.add_mutually_exclusive_group()
    operation.add_argument("--create", action="store_true")
    operation.add_argument("--revision", help="Register a bundle manually uploaded at this revision")
    hub.add_argument("--apply-prepared-card", action="store_true",
                     help="Apply metadata and prose from the prepared dataset card")
    hub.add_argument("--public", action="store_true", help="Create a public dataset with --create")
    hub.set_defaults(action=publish, backend="huggingface")
    r2 = commands.add_parser("publish-r2")
    r2.add_argument("--endpoint", default=os.environ.get("R2_ENDPOINT") or DEFAULT_R2_ENDPOINT,
                    help="R2 S3 endpoint (overrides R2_ENDPOINT and the configured default)")
    r2.add_argument("--bucket", default=os.environ.get("R2_BUCKET") or DEFAULT_R2_BUCKET,
                    help="R2 bucket (overrides R2_BUCKET and the configured default)")
    r2.add_argument("--key-prefix", help="prepend a directory prefix to R2 object keys")
    r2.add_argument("--aws-profile", required=True, help="named AWS profile for R2 credentials")
    r2.add_argument("--public-base-url", help="public HTTPS base URL (required for a custom bucket)")
    r2.set_defaults(action=publish, backend="r2")
    for publisher in (hub, r2):
        publisher.add_argument("--bundle", required=True, type=Path)
        publisher.add_argument("--registry", required=True, type=Path)
    fetch = commands.add_parser("download")
    fetch.add_argument("--registry", type=Path, help="local registry checkout (defaults to the configured Git remote)")
    fetch.add_argument("--collection", required=True)
    fetch.add_argument("--root", required=True, type=Path,
                       help="parent directory for the restored collection")
    fetch.add_argument("--resource", action="append", help="Resource ID (kind/name/split), repeatable")
    fetch.add_argument("--overwrite", action="store_true")
    fetch.set_defaults(action=download)
    args = parser.parse_args()
    if args.command == "publish-hf":
        if args.public and not args.create:
            hub.error("--public requires --create")
        if args.revision:
            if args.apply_prepared_card:
                hub.error("--apply-prepared-card requires direct publishing")
            if args.readme is not None:
                hub.error("--readme requires direct publishing")
        elif args.readme is None:
            hub.error("--readme PATH is required for direct publishing")
    try:
        args.action(args)
    except (ValueError, OSError, KeyError, ImportError, yaml.YAMLError, subprocess.CalledProcessError) as error:
        print(f"Resource operation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
