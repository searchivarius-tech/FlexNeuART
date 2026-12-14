"""Model 1 aligned corpus publishing and paired restore."""

from argparse import Namespace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import collection, formats, storage


class BitextTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "bitext"
        self.source.mkdir()
        self.items = []
        for field in ("raw", "stem"):
            for prefix, text in (("answer_", "  café\t "), ("question_", "東京 ? ")):
                (self.source / (prefix + field)).write_bytes(
                    f"{text}\n\n{text}\n{field}\n".encode())
            self.items.append(dict(kind="bitext", name=field, configuration="bitext_" + field,
                                   split="train", field=field, source="bitext", target="bitext"))
        self.registry = self.root / "registry"
        self.registry.mkdir()
        self.bundle = self.root / "bundle"
        spec = self.root / "spec.yaml"
        collection.write_yaml(spec, {"collection": "demo", "resources": self.items})
        self.prep = Namespace(root=self.root, spec=spec, bundle=self.bundle)
        self.fetch = Namespace(collection="demo", registry=self.registry, root=self.root / "out",
                               resource=["bitext/raw/train"], overwrite=False)

    def publish(self):
        collection.prepare(self.prep)
        readme = self.root / "README.md"
        readme.touch()
        args = Namespace(bundle=self.bundle, registry=self.registry, backend="huggingface",
                         repo="org/demo", create=False, public=False, revision=None,
                         apply_prepared_card=False, readme=readme)
        with patch.object(storage, "push_hub", return_value="pinned"):
            collection.publish(args)
        self.manifest = self.registry / "demo/collection.yaml"
        def fetch(file):
            self.assertEqual(file["revision"], "pinned")
            return self.bundle / "hub" / file["file"]
        mock = patch.object(storage, "download_hub", side_effect=fetch)
        self.download = mock.start()
        self.addCleanup(mock.stop)

    def test_round_trip(self):
        self.publish()
        collection.download(self.fetch)
        self.download.assert_called_once()
        file = self.download.call_args.args[0]
        rows = list(formats.read_rows(self.bundle / "hub" / file["file"]))
        self.assertEqual(rows[0], {"answer": "  café\t ", "question": "東京 ? "})
        self.fetch.resource = ["bitext/stem/train"]
        collection.download(self.fetch)
        for native in self.source.iterdir():
            self.assertEqual(native.read_bytes(), (self.fetch.root / "demo/bitext" / native.name).read_bytes())

    def test_invalid_sources(self):
        answer, question = (self.source / (key + "_raw") for key in ("answer", "question"))
        for longer, shorter in ((answer, question), (question, answer)):
            longer.write_bytes(b"\nextra")
            shorter.write_bytes(b"\n")
            with self.assertRaisesRegex(ValueError, longer.name + ": unmatched bitext line 2"):
                collection.prepare(self.prep)
            self.assertFalse(self.bundle.exists())
        answer.write_bytes(b"")
        question.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "No rows"):
            collection.prepare(self.prep)
        question.unlink()
        with self.assertRaises(FileNotFoundError):
            collection.prepare(self.prep)

    def test_collisions(self):
        self.publish()
        resources = collection.read_yaml(self.manifest)["resources"]
        for target in ("bitext/answer_raw", "bitext/question_raw", "bitext/question_raw/sub"):
            resources["model1/test/train"] = {"kind": "model1", "files": [{"target": target}]}
            with self.assertRaisesRegex(ValueError, "Local path"):
                collection.check_local_targets(resources)

    def test_preserve_destinations(self):
        self.publish()
        out = self.fetch.root / "demo/bitext"
        out.mkdir(parents=True)
        answer, question = out / "answer_raw", out / "question_raw"
        question.write_bytes(b"old question")
        with self.assertRaisesRegex(ValueError, "already exists"):
            collection.download(self.fetch)
        self.download.assert_not_called()
        self.assertFalse(answer.exists())
        answer.write_bytes(b"old answer")
        self.fetch.overwrite = True
        replace = os.replace
        def fail_second(src, dst):
            if dst == question:
                raise OSError("second install failed")
            replace(src, dst)
        with patch.object(os, "replace", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "second install failed"):
                collection.download(self.fetch)
        self.assertEqual(answer.read_bytes(), b"old answer")
        self.assertEqual(question.read_bytes(), b"old question")

        manifest = collection.read_yaml(self.manifest)
        file = manifest["resources"]["bitext/raw/train"]["files"][0]
        path = self.bundle / "hub" / file["file"]
        for invalid in ({}, {"answer": "valid", "question": 42},
                        {"answer": "two\nlines", "question": "q"}):
            formats.write_rows(path, [{"answer": "", "question": ""}, invalid])
            file["sha256"] = collection.checksum(path)
            collection.write_yaml(self.manifest, manifest)
            with self.assertRaisesRegex(ValueError, "bitext row 2"):
                collection.download(self.fetch)
            self.assertEqual(answer.read_bytes(), b"old answer")
            self.assertEqual(question.read_bytes(), b"old question")
