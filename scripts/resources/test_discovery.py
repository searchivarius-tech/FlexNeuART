"""Exercise deterministic inventory and Lucene index restore."""

from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import collection, discovery, formats, storage
from .test_collection import LocalR2


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.root = self.work / "source"
        self.root.mkdir()

    def put(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def draft(self, name, **overrides):
        args = dict(root=self.root, output=self.work / name, collection="sample",
                    base_spec=None, exclude_path=[], query_fields="*", document_fields=[])
        args.update(overrides)
        discovery.discover(Namespace(**args))
        return args["output"]

    def test_discover_and_prepare(self):
        self.put("input_data/dev/QuestionFields.jsonl",
                 '{"DOCNO":"q","text":"query"}\n{"DOCNO":"other","extra":"sparse"}\n')
        self.put("input_data/pass/AnswerFields.jsonl", '{"DOCNO":"p","text":"passage"}\n')
        self.put("input_data/dev/qrels.txt", "q 0 p 1\n")
        self.put("derived_data/trec_runs_cached/bm25/dev/run_1", "q Q0 p 1 2 bm25\n")
        self.put("results/dev/broken/trec_runs/run_1", "ignored\n")
        cedr = "derived_data/cedr_train/text"
        for filename, contents in {
            "data_query.tsv": "query\tq\tquery\n",
            "data_docs.tsv": "doc\tp\tpositive\ndoc\tn\tnegative\n",
            "train_pairs.tsv": "q\tp\t1\nq\tn\t0\n",
            "qrels.txt": "q 0 p 1\n",
            "test_run.txt": "q Q0 p 1 2 bm25\n",
        }.items():
            self.put(f"{cedr}/{filename}", contents)
        self.put("derived_data/bitext/answer_text", "passage\n")
        self.put("derived_data/bitext/question_text", "query\n")
        self.put("derived_data/bitext/question_unmatched", "review\n")
        for filename in ("source.vcb", "target.vcb", "output.t1.5.bin"):
            self.put(f"derived_data/giza/text/{filename}", "model\n")
        self.put("derived_data/ir_models/bert/model.best", "checkpoint")
        self.put("exper_desc.best/models/model.model", "## RankNet")
        self.put("exper_desc.best/run.json", '[{"modelFinal": "exper_desc.best/models/model.model"}]')
        self.put("lucene_index/segments_1", "committed")
        self.put("lucene_index/write.lock", "")
        base = self.work / "base.yaml"
        collection.write_yaml(base, {"collection": "sample", "resources": [
            {"kind": "queries", "name": "published", "configuration": "previous", "split": "dev",
             "source": "input_data/dev/QuestionFields.jsonl", "target": "custom/queries.jsonl", "fields": ["text"]},
            {"kind": "runs", "name": "ignore", "configuration": "ignore", "split": "dev",
             "source": "results/dev/broken/trec_runs/run_1", "target": "ignored"},
            {"kind": "training_triples", "name": "recipe", "configuration": "recipe", "split": "train",
             "target": "derived_data/triples.jsonl", "sampling": {"epochs": 1, "negatives": 1, "seed": 3},
             "qrels": f"{cedr}/qrels.txt", "train_pairs": f"{cedr}/train_pairs.tsv",
             "datafiles": [f"{cedr}/data_query.tsv", f"{cedr}/data_docs.tsv"]},
        ]})
        with redirect_stderr(StringIO()) as stderr:
            spec = self.draft("first.yaml", base_spec=base)
            second = self.draft("second.yaml", base_spec=base)
        self.assertEqual(spec.read_bytes(), second.read_bytes())
        self.assertIn("unmatched bitext", stderr.getvalue())
        self.assertNotIn("results/", spec.read_text() + stderr.getvalue())
        self.assertLess(spec.read_text().index("# CEDR"), spec.read_text().index("test_run.txt"))
        items = collection.read_yaml(spec)["resources"]
        self.assertEqual({item["kind"] for item in items}, collection.HF_KINDS | collection.R2_KINDS)
        bundle = self.work / "bundle"
        collection.prepare(Namespace(root=self.root, spec=spec, bundle=bundle))
        resources = collection.read_yaml(bundle / "prepared.yaml")["resources"]
        queries = resources["queries/published/dev"]["files"][0]
        self.assertEqual(queries["fields"], ["query_id", "extra", "text"])
        self.assertEqual(queries["target"], "custom/queries.jsonl")
        self.assertEqual(list(formats.read_rows(bundle / "hub" / queries["file"])),
                         [{"query_id": "q", "text": "query"}, {"query_id": "other", "extra": "sparse"}])
        documents = resources["documents/passages/pass"]["files"][0]
        self.assertEqual(documents["fields"], ["doc_id"])
        self.assertTrue(all(not file["target"].startswith("exper_desc.best/models/")
                            for file in resources["experiment_config/exper_desc_best/default"]["files"]))
        self.put("input_data/dev/QuestionFields.jsonl.gz", "ambiguous")
        with self.assertRaisesRegex(ValueError, "Competing variants"):
            self.draft("conflict.yaml")

    def test_giza_and_bitext_directory_variants(self):
        suffixes = ("", "_generated", "_revised")
        for suffix in suffixes:
            self.put(f"derived_data/bitext{suffix}/answer_text", "Passage\n")
            self.put(f"derived_data/bitext{suffix}/question_text", "Query\n")
            for filename in ("source.vcb", "target.vcb", "output.t1.5.bin"):
                self.put(f"derived_data/giza{suffix}/text/{filename}", "Model\n")

        spec = self.draft("variants.yaml")
        bundle = self.work / "variants-bundle"
        collection.prepare(Namespace(root=self.root, spec=spec, bundle=bundle))
        resources = collection.read_yaml(bundle / "prepared.yaml")["resources"]
        self.assertEqual(set(resources), {
            f"{kind}/{directory}{suffix}_text/default"
            for kind, directory in (("bitext", "bitext"), ("model1", "giza"))
            for suffix in suffixes
        })
        for suffix in suffixes:
            bitext = resources[f"bitext/bitext{suffix}_text/default"]["files"][0]
            self.assertEqual(bitext["targets"], {
                "answer": f"derived_data/bitext{suffix}/answer_text",
                "question": f"derived_data/bitext{suffix}/question_text",
            })
            model = resources[f"model1/giza{suffix}_text/default"]["files"]
            self.assertEqual({file["target"] for file in model}, {
                f"derived_data/giza{suffix}/text/{filename}"
                for filename in ("source.vcb", "target.vcb", "output.t1.5.bin")
            })
        excluded = self.draft("excluded.yaml", base_spec=spec, exclude_path=[
            "derived_data/bitext_revised", "derived_data/giza_generated",
        ])
        items = collection.read_yaml(excluded)["resources"]
        self.assertEqual({collection.resource_id(item) for item in items}, set(resources) - {
            "bitext/bitext_revised_text/default", "model1/giza_generated_text/default",
        })

    def test_lucene_restore_and_replace(self):
        for name, contents in (("segments_1", "committed"), ("_0.cfs", "index"), ("write.lock", "")):
            self.put(f"lucene_index/{name}", contents)
        spec = self.draft("index.yaml")
        bundle, registry = self.work / "bundle", self.work / "registry"
        registry.mkdir()
        collection.prepare(Namespace(root=self.root, spec=spec, bundle=bundle))
        publish = Namespace(bundle=bundle, registry=registry, backend="r2", endpoint="unused",
                            bucket="test", aws_profile="test", public_base_url=LocalR2.public_url("test"))
        fetch = Namespace(root=self.work / "restored", registry=registry, collection="sample",
                          resource=None, overwrite=False)
        backend = self.work / "backend"
        r2 = LocalR2(backend)
        with patch.object(storage, "r2_client", return_value=r2), \
             patch.object(storage, "urlopen", side_effect=r2.open_public):
            collection.publish(publish)
            collection.download(fetch)
            target = fetch.root / "sample/lucene_index"
            self.assertEqual({path.name for path in target.iterdir()}, {"segments_1", "_0.cfs"})
            with self.assertRaisesRegex(ValueError, "Cannot replace"):
                collection.download(fetch)
            fetch.overwrite = True
            (target / "segments_9").write_text("stale")
            collection.download(fetch)
            self.assertFalse((target / "segments_9").exists())
            (target / "_0.cfs").write_text("previous")
            rename = Path.rename

            def fail_install(path, destination):
                if path.name.startswith(".lucene-stage-"):
                    raise OSError("simulated install failure")
                return rename(path, destination)

            with patch.object(Path, "rename", fail_install):
                with self.assertRaisesRegex(OSError, "simulated install failure"):
                    collection.download(fetch)
            self.assertEqual((target / "_0.cfs").read_text(), "previous")
            next(backend.rglob("_0.cfs")).write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                collection.download(fetch)
            self.assertEqual((target / "_0.cfs").read_text(), "previous")
