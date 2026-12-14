"""Exercise preparation, registration, and restoration with local backend doubles."""

from argparse import Namespace
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlsplit

from . import collection, formats, storage


class LocalR2:
    def __init__(self, root):
        self.root = root

    def upload_file(self, source, bucket, key):
        target = self.root / bucket / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    @staticmethod
    def public_url(bucket):
        return f"https://{bucket}.example.test"

    def open_public(self, request, *, timeout):
        url = request.full_url
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname.endswith(".example.test"):
            raise ValueError(f"Unexpected public URL: {url}")
        bucket = parts.hostname.removesuffix(".example.test")
        return (self.root / bucket / unquote(parts.path.lstrip("/"))).open("rb")


class CollectionTest(unittest.TestCase):
    def test_publish_and_restore(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "queries.jsonl").write_text(
                '{"DOCNO":"q","text":"query","omit":"secret"}\n', encoding="utf-8")
            (root / "qrels.txt").write_text("q 0 p 1\n", encoding="utf-8")
            (root / "run.txt").write_text("q Q0 p 1 2.5 demo\n", encoding="utf-8")
            (root / "data.tsv").write_text(
                "query\tq\tquery\ndoc\tp\tpositive\ndoc\tn\tnegative\n", encoding="utf-8")
            (root / "pairs.tsv").write_text("q\tp\t1.0\nq\tn\n", encoding="utf-8")
            (root / "model1").mkdir()
            (root / "model1/source.vcb").write_bytes(b"vocabulary")
            items = [
                self.hub_item("queries", "queries.jsonl", fields=["text"]),
                self.hub_item("qrels", "qrels.txt"),
                self.hub_item("runs", "run.txt"),
                self.hub_item("training_text", "data.tsv"),
                self.hub_item("training_pairs", "pairs.tsv"),
                self.hub_item("training_triples", "triples.jsonl",
                              datafiles=["data.tsv"], qrels="qrels.txt", train_pairs="pairs.tsv",
                              sampling={"epochs": 2, "negatives": 1, "seed": 17}),
                dict(kind="model1", name="test", split="train", version="v1",
                     source="model1", target="model1"),
            ]
            bundle, registry, restore_parent = (root / name for name in ("bundle", "registry", "restored"))
            restored = restore_parent / "demo"
            registry.mkdir()
            spec = root / "spec.yaml"
            collection.write_yaml(spec, {"collection": "demo", "resources": items})
            prep = Namespace(root=root, spec=spec, bundle=bundle)
            collection.prepare(prep)
            readme = root / "README.md"
            readme.touch()
            hf = Namespace(bundle=bundle, registry=registry, backend="huggingface",
                           repo="org/demo", create=False, public=False, revision=None,
                           apply_prepared_card=False, readme=readme)
            r2 = Namespace(bundle=bundle, registry=registry, backend="r2",
                           endpoint=collection.DEFAULT_R2_ENDPOINT, bucket=collection.DEFAULT_R2_BUCKET,
                           aws_profile="sample", public_base_url=None)
            fetch = Namespace(root=restore_parent, registry=registry, collection="demo",
                              resource=None, overwrite=False)
            backend = LocalR2(root / "bucket-data")
            with patch.object(collection, "DEFAULT_R2_PUBLIC_BASE_URL", backend.public_url(r2.bucket)), \
                 patch.object(storage, "urlopen", side_effect=backend.open_public) as public, \
                 patch.object(storage, "push_hub", return_value="pinned") as push, \
                 patch.object(storage, "download_hub", side_effect=lambda file: bundle / "hub" / file["file"]) as hub_download, \
                 patch.object(storage, "r2_client", return_value=backend) as upload_client:
                push.side_effect = OSError("transfer failed")
                with self.assertRaisesRegex(OSError, "transfer failed"):
                    collection.publish(hf)
                self.assertFalse((registry / "datasets.yaml").exists())
                push.side_effect = None
                collection.publish(hf)
                custom_bucket = Namespace(**{**vars(r2), "bucket": "custom"})
                with self.assertRaisesRegex(ValueError, "--public-base-url"):
                    collection.publish(custom_bucket)
                upload_client.assert_not_called()
                collection.publish(r2)
                manifest_path = registry / "demo/collection.yaml"
                resource_id = "model1/test/train"
                recorded = collection.read_yaml(manifest_path)
                model_file = recorded["resources"][resource_id]["files"][0]
                self.assertEqual(model_file["public_base_url"], backend.public_url(r2.bucket))
                original_key = model_file["key"]
                good_url = model_file.pop("public_base_url")
                for bad_url in (None, "http://bucket.example.test", "https://", "https://host/#fragment"):
                    if bad_url is not None:
                        model_file["public_base_url"] = bad_url
                    collection.write_yaml(manifest_path, recorded)
                    with self.assertRaisesRegex(ValueError, r"model1/test/train, R2 key .*source.vcb"):
                        collection.download(fetch)
                    self.assertFalse(restored.exists())
                    public.assert_not_called()
                    hub_download.assert_not_called()
                model_file["public_base_url"] = good_url
                collection.write_yaml(manifest_path, recorded)
                with patch.dict(sys.modules, {"boto3": None, "botocore": None}):
                    collection.download(fetch)
                self.assertEqual(upload_client.call_count, 1)
                public.assert_called_once()
                request, = public.call_args.args
                self.assertEqual(request.full_url, f"{good_url}/{original_key}")
                self.assertEqual(request.get_header("User-agent"), f"FlexNeuART/{storage.__version__}")
                self.assertTrue(original_key.startswith("demo/"))
                r2.key_prefix = "flexneuart-data"
                collection.publish(r2)
                record = collection.read_yaml(manifest_path)["resources"][resource_id]["files"][0]
                expected_key = f"flexneuart-data/{original_key}"
                self.assertEqual(record["key"], expected_key)
                self.assertEqual(record["bucket"], r2.bucket)
                uploaded = root / "bucket-data" / r2.bucket / expected_key
                self.assertEqual(uploaded.read_bytes(), b"vocabulary")
                # Use an empty destination so this verifies the prefixed download independently.
                prefixed_fetch = Namespace(**{**vars(fetch), "root": root / "prefixed", "resource": [resource_id]})
                collection.download(prefixed_fetch)
                self.assertEqual((prefixed_fetch.root / "demo/model1/source.vcb").read_bytes(), b"vocabulary")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    collection.download(fetch)
                staged = bundle / "hub/data/queries/train.jsonl.gz"
                staged.write_bytes(b"damaged")
                fetch.resource = ["queries/test/train"]
                fetch.overwrite = True
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    collection.download(fetch)
            self.assertEqual(list(formats.read_rows(restored / "queries.jsonl")),
                             [{"DOCNO": "q", "text": "query"}])
            self.assertEqual(list(formats.read_rows(restored / "triples.jsonl")), [
                {"anchor": "query", "positive": "positive", "negative": "negative"},
                {"anchor": "query", "positive": "positive", "negative": "negative"},
            ])
            for name in ("qrels.txt", "run.txt", "data.tsv", "pairs.tsv", "model1/source.vcb"):
                self.assertEqual((root / name).read_bytes(), (restored / name).read_bytes())
            manifest = collection.read_yaml(registry / "demo/collection.yaml")
            self.assertEqual(manifest["resources"]["runs/test/train"]["files"][0]["revision"], "pinned")
            self.assertEqual(len(manifest["resources"]), len(items))

    def test_project_and_restore_query_and_document_fields(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "native.jsonl"
            source.write_text('{"DOCNO":"001","text":"café","private":"omit"}\n', encoding="utf-8")
            for kind, id_column in (("queries", "query_id"), ("documents", "doc_id")):
                for fields in ([], ["text", "DOCNO", "text"]):
                    with self.subTest(kind=kind, fields=fields):
                        item = self.hub_item(kind, source.name, fields=fields)
                        prepared = collection.prepare_hf(item, root, root / "hub")
                        self.assertEqual(prepared["fields"], [id_column, "text"] if fields else [id_column])
                        hub_file = root / "hub" / prepared["file"]
                        selected = {"text": "café"} if fields else {}
                        self.assertEqual(list(formats.read_rows(hub_file)), [{id_column: "001", **selected}])
                        restored = root / "restored.jsonl.gz"
                        formats.restore_jsonl(hub_file, restored, kind)
                        self.assertEqual(list(formats.read_rows(restored)), [{"DOCNO": "001", **selected}])

                with self.assertRaisesRegex(ValueError, "reserved"):
                    collection.prepare_hf(self.hub_item(kind, source.name, fields=[id_column]), root, root / "hub")

                legacy = root / "legacy.jsonl.gz"
                old_row = {"DOCNO": "001", "text": "café"}
                formats.write_rows(legacy, [old_row])
                formats.restore_jsonl(legacy, restored, kind)
                self.assertEqual(list(formats.read_rows(restored)), [old_row])
                formats.write_rows(legacy, [{**old_row, id_column: "001"}])
                with self.assertRaisesRegex(ValueError, "ambiguous identifiers"):
                    formats.restore_jsonl(legacy, restored, kind)

    def test_card_preserves_existing_splits_and_prose(self):
        card = storage.dataset_readme([dict(configuration="queries", split="train", file="train.jsonl")],
                                      "---\nlicense: apache-2.0\n---\nDataset description\n")
        card = storage.dataset_readme([dict(configuration="queries", split="dev", file="dev.jsonl")], card)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("path: train.jsonl", card)
        self.assertIn("path: dev.jsonl", card)
        self.assertTrue(card.endswith("Dataset description\n"))

    def test_publish_checks_paths_before_transfer(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "bundle"
            for directory in (bundle / "hub", bundle / "r2"):
                directory.mkdir(parents=True)
                (directory / "data").write_bytes(b"content")
            digest = collection.checksum(bundle / "hub/data")
            published = {"backend": "huggingface", "files": [{"target": "out/data"}]}
            manifest = root / "demo/collection.yaml"
            readme = root / "README.md"
            readme.touch()
            collection.write_yaml(manifest, {"schema": 1, "collection": "demo",
                                             "resources": {"existing": published}})
            before = manifest.read_bytes()
            for backend, target in (("huggingface", "out/./data"), ("r2", "out")):
                resource = {"backend": backend, "files": [
                    {"target": target, "file": "data", "sha256": digest}]}
                collection.write_yaml(bundle / "prepared.yaml", {
                    "schema": 1, "collection": "demo", "resources": {"incoming": resource}})
                args = Namespace(bundle=bundle, registry=root, backend=backend, revision=None, readme=readme)
                with patch.object(storage, "push_hub") as hub, patch.object(storage, "r2_client") as r2:
                    with self.assertRaisesRegex(ValueError, r"(?=.*out)(?=.*existing)(?=.*incoming)"):
                        collection.publish(args)
                    hub.assert_not_called()
                    r2.assert_not_called()
                self.assertEqual(manifest.read_bytes(), before)
                self.assertFalse((root / "datasets.yaml").exists())
            resource = {"backend": "huggingface", "files": [
                {"target": "out/data", "file": "data", "sha256": digest}]}
            collection.write_yaml(bundle / "prepared.yaml", {
                "schema": 1, "collection": "demo", "resources": {"existing": resource}})
            args = Namespace(bundle=bundle, registry=root, backend="huggingface", repo="org/demo",
                             revision=None, create=False, public=False, apply_prepared_card=False, readme=readme)
            with patch.object(storage, "push_hub", return_value="updated") as hub:
                collection.publish(args)
                hub.assert_called_once()
            self.assertEqual(collection.read_yaml(manifest)["resources"]["existing"]["files"][0]
                             ["revision"], "updated")

    def test_publish_readme_argument(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            readme = root / "README.md"
            command = ["collection", "publish-hf", "--bundle", str(root / "bundle"),
                       "--registry", str(root), "--repo", "org/demo"]
            with patch("sys.argv", command), patch("sys.stderr") as stderr:
                with self.assertRaises(SystemExit) as error:
                    collection.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--readme PATH is required", str(stderr.write.call_args_list))

            with patch("sys.argv", command + ["--readme", str(readme)]), \
                 patch("sys.stderr") as stderr, patch("huggingface_hub.HfApi") as hub:
                self.assertEqual(collection.main(), 1)
                self.assertIn(f"Expected a README file: {readme}", str(stderr.write.call_args_list))

                readme.write_bytes(b"\xff")
                self.assertEqual(collection.main(), 1)
                self.assertIn(f"README is not valid UTF-8: {readme}", str(stderr.write.call_args_list))

                with patch.object(Path, "read_text", side_effect=PermissionError("README permission denied")):
                    self.assertEqual(collection.main(), 1)
                self.assertIn("README permission denied", str(stderr.write.call_args_list))
                hub.assert_not_called()

            bundle = root / "bundle"
            resource_file = bundle / "hub" / "data.jsonl"
            resource_file.parent.mkdir(parents=True)
            resource_file.write_bytes(b"payload")
            collection.write_yaml(bundle / "prepared.yaml", {
                "schema": 1, "collection": "demo", "resources": {
                    "queries/test/dev": {"backend": "huggingface", "files": [{
                        "target": "data.jsonl", "file": "data.jsonl",
                        "sha256": collection.checksum(resource_file),
                    }]},
                },
            })
            register = command + ["--revision", "manual"]
            with patch("sys.argv", register), patch("huggingface_hub.HfApi") as hub, \
                 patch.object(storage, "download_hub", return_value=resource_file):
                hub.return_value.dataset_info.return_value.sha = "registered"
                self.assertEqual(collection.main(), 0)
                hub.return_value.create_commit.assert_not_called()
            with patch("sys.argv", register + ["--readme", str(readme)]), patch("sys.stderr") as stderr:
                with self.assertRaises(SystemExit) as error:
                    collection.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--readme requires direct publishing", str(stderr.write.call_args_list))

    def test_direct_upload_card_policy(self):
        from huggingface_hub.errors import RepositoryNotFoundError

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").write_bytes(b"payload")
            (root / "README.md").write_text("---\nlicense: mit\n---\nPrepared prose\n", encoding="utf-8")
            previous = root / "remote.md"
            previous.write_text(storage.dataset_readme(
                [dict(configuration="queries", split="train", file="train")],
                "---\nlicense: apache-2.0\nlanguage: en\n---\nRemote prose\n"),
                encoding="utf-8")
            files = [dict(configuration="queries", split="dev", file="data")]
            for new, apply, readme_body in (
                (True, False, ""),
                (False, False, ""),
                (False, True, ""),
                (False, True, "# Dataset description\n"),
                (False, False, "# Dataset description\n"),
            ):
                api = Mock()
                head = SimpleNamespace(sha="head")
                if new:
                    response = Mock(headers={}, text="")
                    response.json.side_effect = ValueError("no body")
                    missing = RepositoryNotFoundError("missing", response=response)
                    api.dataset_info.side_effect = [missing, head]
                else:
                    api.dataset_info.return_value = head
                api.hf_hub_download.return_value = str(previous)
                api.create_commit.return_value.oid = "revision"
                with patch("huggingface_hub.HfApi", return_value=api):
                    self.assertEqual(storage.push_hub("org/demo", files, root, True, False, apply, readme_body),
                                     "revision")
                kwargs = api.create_commit.call_args.kwargs
                self.assertEqual(kwargs["parent_commit"], "head")
                card = kwargs["operations"][-1].path_or_fileobj.decode("utf-8")
                metadata, body = storage.split_card(card)
                self.assertEqual(metadata["license"], "mit" if new or apply else "apache-2.0")
                expected_body = readme_body.strip() or ("Prepared prose" if new or apply else "Remote prose")
                self.assertEqual(body.strip(), expected_body)
                splits = {part["split"] for part in metadata["configs"][0]["data_files"]}
                self.assertEqual(splits, {"dev"} if new else {"train", "dev"})
                if new:
                    api.create_repo.assert_called_once()
                else:
                    self.assertEqual(metadata["language"], "en")
                    api.create_repo.assert_not_called()

    @staticmethod
    def hub_item(kind, name, **extra):
        return dict(kind=kind, name="test", configuration=kind, split="train",
                    source=name, target=name, **extra)
