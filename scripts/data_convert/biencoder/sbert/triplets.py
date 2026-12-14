"""Shared SentenceBERT triplet sampling for the converter and publisher."""

import numpy as np

from flexneuart import config as cfg

if __package__:
    from .sampler import TrainSamplerFixedChunkSizeUnique
else:
    from sampler import TrainSamplerFixedChunkSizeUnique


def iter_triplets(queries, docs, qrels, train_pairs, epochs, negatives, seed):
    sampler = TrainSamplerFixedChunkSizeUnique(
        train_pairs=train_pairs, neg_qty_per_query=negatives, qrels=qrels,
        epoch_repeat_qty=epochs, do_shuffle=False,
        rng=np.random.RandomState(seed) if seed is not None else None,
    )
    for group in sampler:
        qid, pos_id = group.qid, str(group.pos_id)
        for neg_id in map(str, group.neg_ids):
            ids = {cfg.SBERT_QUERY_ID_FIELD: qid,
                   cfg.SBERT_POSITIVE_DOC_ID_FIELD: pos_id,
                   cfg.SBERT_NEGATIVE_DOC_ID_FIELD: neg_id}
            texts = {cfg.SBERT_ANCHOR_FIELD: queries[qid],
                     cfg.SBERT_POSITIVE_FIELD: docs[pos_id],
                     cfg.SBERT_NEGATIVE_FIELD: docs[neg_id]}
            yield ids, texts
