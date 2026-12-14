#!/usr/bin/env python
import argparse
import json

from flexneuart import config as cfg
import flexneuart.io.train_data
from flexneuart.io.qrels import read_qrels_dict
from flexneuart.io.runs import read_run_dict

if __package__:
    from .triplets import iter_triplets
else:
    from triplets import iter_triplets


def main_cli():
    parser = argparse.ArgumentParser('Convert CEDR format to sentence bert triplets')
    
    parser.add_argument('--datafiles', metavar='data files', help='data files: docs & queries',
                        type=str, nargs='+', required=True)

    parser.add_argument('--qrels', metavar='QREL file', help='QREL file',
                        type=str, required=True)

    parser.add_argument('--train_pairs', metavar='paired train data', help='paired train data',
                        type=str, required=True)
    
    parser.add_argument('--output_dir', metavar='path to store the file containing training triplets', help='output path',
                        type=str, required=True)
    
    parser.add_argument('--neg_qty_per_query', metavar='listwise negatives',
                        help='Number of negatives per query for a listwise loss',
                        type=int, default=2)

    parser.add_argument('--valid_run', metavar='validation file', help='validation file',
                        type=str, required=True)

    parser.add_argument('--epochs', type=int, default=1, help='Number of sampling passes')
    parser.add_argument('--seed', type=int, help='Random seed for reproducible triplets')
    args = parser.parse_args()

    if args.epochs < 1 or args.neg_qty_per_query < 1:
        parser.error('Epochs and negatives per query must be positive')

    queries, docs = flexneuart.io.train_data.read_datafiles(args.datafiles)

    qrelf = args.qrels
    qrels = read_qrels_dict(qrelf)

    train_pairs_all = flexneuart.io.train_data.read_pairs_dict(args.train_pairs)

    valid_run = read_run_dict(args.valid_run)
    
    triplet_id_file_path = args.output_dir + "/train_triplets_id.jsonl"
    triplet_file_path = args.output_dir + "/train_triplets.jsonl"
    with open(triplet_id_file_path, 'w') as id_file, open(triplet_file_path, 'w') as text_file:
        for ids, texts in iter_triplets(queries, docs, qrels, train_pairs_all,
                                       args.epochs, args.neg_qty_per_query, args.seed):
            id_file.write(json.dumps(ids) + '\n')
            text_file.write(json.dumps(texts) + '\n')

    eval_file_path = args.output_dir + "/eval.json"
    with open(eval_file_path, 'w') as eval_file:
        pos_query_qty = 0
        for qid, query_dict in valid_run.items():
            assert qid in queries, f'Missing query text {qid}, validation run'
            positive = []
            negative = []
            has_pos = 0
            for did, _ in query_dict.items():
                if qrels[qid].get(did, 0) > 0:
                    has_pos = 1
                    positive.append(docs[did])
                else:
                    negative.append(docs[did])
            pos_query_qty += has_pos

            d = {cfg.SBERT_EVAL_QUERY_FIELD: queries[qid],
                 cfg.SBERT_POSITIVE_FIELD: positive, cfg.SBERT_NEGATIVE_FIELD: negative}
            eval_file.write(json.dumps(d) + '\n')

    print('Successfully wrote triplet ids file at ', triplet_id_file_path)
    print('Successfully wrote triplet file at ', triplet_file_path)
    print(f'Successfully wrote validation triplets at {eval_file_path}, # of queries: {len(valid_run)}, # of queries with at least one relevant: {pos_query_qty}')
if __name__ == '__main__':
    main_cli()