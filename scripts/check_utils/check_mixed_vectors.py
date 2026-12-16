"""Run with python -m scripts.check_utils.check_mixed_vectors after mvn package."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from flexneuart import configure_classpath, __version__
from flexneuart.io.pack import DenseVector, SparseVector, write_vector_record

JAR_DIR = Path(__file__).resolve().parents[2] / 'java' / 'target'
configure_classpath(str(JAR_DIR))

from jnius import autoclass
from flexneuart.indexing import create_forward_index_explicit_subdirs, create_lucene_index_explicit_subdirs
from flexneuart.retrieval import create_featextr_resource_manager
from flexneuart.retrieval.cand_provider import (JCandidateEntry, PROVIDER_TYPE_LUCENE,
                                                create_cand_provider, run_query)
from flexneuart.retrieval.utils import query_dict_to_dataentry_fields
from flexneuart.ranker import ClassicRanker

PACKAGE = 'edu.cmu.lti.oaqa.flexneuart.'


class MixedVectorTest(unittest.TestCase):
    def test_bytes(self):
        payload = bytes(range(256))
        query = query_dict_to_dataentry_fields({'DOCNO': 'q', 'binary': payload})
        self.assertEqual(bytes(query.getBinary('binary')), payload)

    def test_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            query = dict(DOCNO='q', dense=DenseVector([3, 4]), sparse=SparseVector({9: 4, 2: 3}))
            with (root / 'QuestionFields.bin').open('wb') as out:
                write_vector_record(query, out)
            query['text'] = 'alpha beta'
            (root / 'QuestionFields.jsonl').write_text('{"DOCNO":"q","text":"alpha beta"}\n')
            docs = root / 'docs'
            docs.mkdir()
            with (docs / 'AnswerFields.bin').open('wb') as out:
                write_vector_record(dict(DOCNO='d', dense=DenseVector([0, 2]),
                                         sparse=SparseVector([(2, 10)])), out)
                write_vector_record(dict(DOCNO='z', dense=DenseVector([0, 0]),
                                         sparse=SparseVector({})), out)
            (docs / 'AnswerFields.jsonl').write_text(
                '{"DOCNO":"d","text":"alpha beta"}\n{"DOCNO":"z","text":"alpha"}\n')
            (root / 'words.txt').write_text('alpha 1 0\nbeta 0 1\n')
            for field in ('dense', 'sparse', 'text'):
                binary = field != 'text'
                create_forward_index_explicit_subdirs(
                    temp, ['docs'], str(root / 'fwd'), field, 'dataDict',
                    'binary' if binary else 'parsedText', store_type='lucene',
                    datafile_name='AnswerFields.bin' if binary else 'AnswerFields.jsonl', expected_qty=2)
            create_lucene_index_explicit_subdirs(temp, ['docs'], str(root / 'lucene'), 'text',
                                                 datafile_name='AnswerFields.jsonl')
            manager = create_featextr_resource_manager(temp, 'fwd', embed_root_dir='.')
            provider = create_cand_provider(manager, PROVIDER_TYPE_LUCENE, 'lucene')
            _, candidates = run_query(provider, 2, query)
            self.assertEqual({c.doc_id for c in candidates}, {'d', 'z'})
            reader = autoclass(PACKAGE + 'utils.DataEntryReader')
            from_file = reader.readParallelQueryData(str(root / 'QuestionFields')).get(0)

            online = query_dict_to_dataentry_fields(query)
            java_candidates = [JCandidateEntry(c.doc_id, c.score) for c in candidates]
            for field in ('dense', 'sparse'):
                self.assertEqual(bytes(online.getBinary(field)), bytes(from_file.getBinary(field)))

            # Raw component scores are 8 and 30. Cosines are 0.8 and 0.6.
            for dense in (False, True):
                for sparse in (False, True):
                    components = [
                        dict(type='DocDenseEmbedDotProd', params=dict(indexFieldName='dense', useL2Norm=dense)),
                        dict(type='DocSparseEmbedDotProd', params=dict(indexFieldName='sparse', useL2Norm=sparse))]
                    scores = [0.8 if dense else 8, 0.6 if sparse else 30]
                    with self.subTest(dense=dense, sparse=sparse):
                        self.check_export(root, components, [0.4, 0.6])
                        ranker = ClassicRanker(manager, 'features.json', 'weights.model')
                        for source in (online, from_file):
                            features = ranker.feat_extr.getFeatures(java_candidates, source)
                            for i, expected in enumerate(scores):
                                self.assertAlmostEqual(features.get('d').get(i), expected, places=5)
                                self.assertEqual(features.get('z').get(i), 0)
                        direct = ranker.rank_candidates(candidates, query)
                        self.assertEqual(direct, ranker.rank_candidates(candidates, from_file))
                        self.assertEqual(direct[1], ('z', 0.0))
                        self.assertAlmostEqual(direct[0][1], 0.4 * scores[0] + 0.6 * scores[1], places=5)
                    if dense == sparse:
                        for i, component in enumerate(components):
                            self.check_export(root, [component], [1])
                            single = ClassicRanker(manager, 'features.json', 'weights.model')
                            field = component['params']['indexFieldName']
                            one_field = {'DOCNO': 'q', field: query[field]}
                            self.assertAlmostEqual(single.score_candidates(candidates, one_field)['d'],
                                                   scores[i], places=5)
                self.check_export(root, [dict(type='AvgWordEmbed', params=dict(
                    indexFieldName='text', useL2Norm=dense, useIDFWeight=False, docEmbedFile='words.txt'))], [1])

    def check_export(self, root, components, weights):
        (root / 'features.json').write_text(json.dumps(components))
        model = ' '.join(f'{i}:{weight}' for i, weight in enumerate(weights, 1))
        (root / 'weights.model').write_text(f'## Coordinate Ascent\n{model}\n')
        check = subprocess.run([
            'java', '-cp', str(JAR_DIR / f'FlexNeuART-{__version__}-fatjar.jar'),
            PACKAGE + 'apps.CheckSparseExportScores', '-collect_dir', str(root),
            '-fwd_index_dir', 'fwd', '-embed_dir', '.', '-extr_json', 'features.json',
            '-model_file', 'weights.model', '-query_file_pref', str(root / 'QuestionFields'),
            '-max_num_query', '1', '-max_num_doc', '2', '-eps_diff', '0.00001'
        ], capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn('# of comparisons: 2 # of differences: 0', check.stdout)


if __name__ == '__main__':
    unittest.main()
