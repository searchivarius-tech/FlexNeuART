# Dense and sparse vectors

Use the same vector objects for online queries, classic reranking and collection
files. Values are packed as float32 without normalization. Configure the Java
classpath before importing the retrieval or ranking modules.

```python
from flexneuart import configure_classpath
from flexneuart.io.pack import DenseVector, SparseVector, write_vector_record

configure_classpath()
from flexneuart.retrieval.cand_provider import run_query

vectors = {
    'DOCNO': 'q1',
    'dense': DenseVector([0.1, 0.2, 0.3]),
    'sparse': SparseVector({103: 0.2, 15: 0.5, 27: 0.8}),
}
query = dict(vectors, text='information retrieval')

# Use a configured candidate provider and ClassicRanker.
_, candidates = run_query(provider, 100, query)
ranked = ranker.rank_candidates(candidates, query)
```

Lucene can use the text field for retrieval and leave the vector fields for
reranking. For vector retrieval, configure NMSLIB with matching query and
document extractors, component order and dimensions.

## Writing and reading binary fields

Open each file once and call `write_vector_record` per entry.

```python
with open('QuestionFields.bin', 'wb') as out:
    write_vector_record(vectors, out)

with open('AnswerFields.bin', 'wb') as out:
    write_vector_record({
        'DOCNO': 'd1',
        'dense': DenseVector([3, 4, 0]),
        'sparse': SparseVector([(27, 2), (15, 1)]),
    }, out)
```

Keep text and other metadata in the corresponding JSONL file. Use matching
string `DOCNO` values and distinct field names across JSONL and binary records.
Build a binary forward index for each document vector field.

* `DenseVector` takes a nonempty one-dimensional sequence, NumPy array or
  PyTorch tensor. Use the same dimension for queries and documents in a field.
* `SparseVector` and `pack_sparse_vect` accept a mapping, pairs, or a flat
  sequence such as `[27, 2, 15, 1]`. They sort by coordinate ID and reject
  duplicates, negative IDs and IDs outside Java's signed 32-bit range.
  Empty sparse vectors are valid. For interleaved NMSLIB exports, the remapped
  ID (original ID times component count plus zero-based component position)
  must also fit in a signed 32-bit integer.
* Both interfaces accept prepacked bytes unchanged. Ensure sparse IDs in those
  payloads are already sorted and unique. Use `pack_vector(vector)` to obtain
  bytes, or `read_json_from_bin(stream)` to read a record. Decode its fields
  with `unpack_dense_vect(record['dense'])` (list) and
  `unpack_sparse_vect(record['sparse'])` (dictionary), all in `flexneuart.io.pack`.

## Scoring and upgrading

This extractor configuration combines dense cosine similarity with a raw
sparse dot product.

```json
[
  {"type": "DocDenseEmbedDotProd", "params": {"indexFieldName": "dense", "useL2Norm": true}},
  {"type": "DocSparseEmbedDotProd", "params": {"indexFieldName": "sparse", "useL2Norm": false}}
]
```

Each extractor applies its own `useL2Norm` setting to queries and documents
before weighting and interleaving. The two precomputed extractors default to
false. A zero vector contributes zero. For a linear model with weights
`1:0.4 2:0.6`, the example scores 0.4 times dense cosine plus 0.6 times sparse
dot product.

**Regenerate affected NMSLIB exports and rebuild their ANN indexes together
with the query-side upgrade.** Older exports ignored normalization for
precomputed vectors with `useL2Norm=true` and forced normalization for
`AvgWordEmbed` with `useL2Norm=false`. Retrieval results can change. The
binary format and forward indexes are unchanged. Existing unsorted sparse
payloads need repacking and reindexing to correct their ordering.

Independent normalization can introduce small rounding differences in
reranking. For extremely small nonzero vectors the change can be larger
because the old pairwise cosine calculation applied an epsilon floor.

To verify the behavior on a temporary collection, run from the repository root
with the Python dependencies installed.

```sh
mvn -f java/pom.xml package
python -m unittest tests.test_vectors
python -m scripts.check_utils.check_mixed_vectors
```

The integration check compares direct and file-based queries, then runs
`CheckSparseExportScores` on non-unit vectors without a running NMSLIB server.
