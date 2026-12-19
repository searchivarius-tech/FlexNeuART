#!/usr/bin/env python
#
#  Copyright 2014+ Carnegie Mellon University
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
import argparse
import json
from pathlib import Path
from threading import Lock

import torch

from flexneuart.config import DEFAULT_VAL_BATCH_SIZE

from flexneuart.models.utils import add_model_init_basic_args
from flexneuart.models.base import ModelSerializer

from flexneuart.text_proc import handle_case

from flexneuart.featextr_server.python_generated.protocol.ExternalScorer import TextEntryRaw
from flexneuart.featextr_server.base import BaseQueryHandler, start_query_server


from flexneuart.models.train.amp import get_amp_processors
from flexneuart.models.train.batching import BatchingValidationGroupByQuery


def load_scoring_model(name):
    path = Path(name).expanduser()
    if not path.is_dir():
        if path.exists() or path.is_symlink():
            holder = ModelSerializer.load_all(str(path))
            return (holder.model, None), holder.max_query_len, holder.max_doc_len

        # Reserve owner/name for Hub IDs when no local entry exists.
        if path.is_absolute() or name.startswith(('./', '../')) or name.count('/') != 1 or len(path.parts) != 2:
            raise FileNotFoundError(f'No local checkpoint at {path}. For a Hub model, use owner/name.')
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo_id=name, repo_type='model'))

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    if config.get('model_type') != 'flexneucore_ranker':
        raise ValueError('expected a FlexNeuCORE Hugging Face export')
    max_query_len = config.get('max_query_len')
    max_doc_len = config.get('max_doc_len')
    if any(type(length) is not int for length in (max_query_len, max_doc_len)):
        raise ValueError('expected integer query/document length limits in config.json')

    settings = dict(local_files_only=True, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(str(path), **settings)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), **settings)
    return (model, tokenizer), max_query_len, max_doc_len


# Candidate score weights cannot be used as of right now unfortunately
class RankQueryHandler(BaseQueryHandler):
    # Exclusive==True means single-threaded processing, which seems to be necessary here (there were hang ups otherwise)
    def __init__(self,
                    model_list,
                    keep_case,
                    batch_size, device_name,
                    max_query_len, max_doc_len,
                    #cand_score_weight,
                    exclusive,
                    amp,
                    debug_print=False):
        super().__init__(exclusive=exclusive)

        self.debug_print = debug_print
        self.batch_size = max(1, batch_size)

        self.amp = amp
        self.do_lower_case = not keep_case

        #self.cand_score_weight = cand_score_weight

        self.max_query_len = max_query_len
        self.max_doc_len = max_doc_len
        self.device_name = device_name
        self.autocast, _ = get_amp_processors(self.amp, self.device_name)
        print('Maximum query/document len %d/%d device: %s' % (self.max_query_len, self.max_doc_len, self.device_name))

        self.model_list = model_list
        # Fast tokenizers can change their padding and truncation settings during a call.
        self.tokenizer_lock = Lock()
        for model, _ in self.model_list:
            model.to(self.device_name)
            # need to be in the eval mode
            model.eval()

    def handle_case(self, text: str):
        return handle_case(self.do_lower_case, text)

    def compute_scores_from_parsed_override(self, query, docs):
        # Sending words array with subsequent concatenation is quite inefficient in Python (very-very inefficient)
        # This is left for compatibility, but you better use the option sendParsedAsRaw in the JSON config file
        # for a Java-based feature extractor
        query_raw = TextEntryRaw(query.id, self.concat_text_entry_words(query))
        docs_raw = []
        for e in docs:
            docs_raw.append(TextEntryRaw(e.id, self.concat_text_entry_words(e)))

        return self.compute_scores_from_raw_override(query_raw, docs_raw)

    def score_batches(self, model, tokenizer, query_data, doc_data, run):
        if tokenizer is None:
            iter_val = BatchingValidationGroupByQuery(batch_size=self.batch_size,
                                                      dataset=(query_data, doc_data),
                                                      model=model,
                                                      max_query_len=self.max_query_len,
                                                      max_doc_len=self.max_doc_len,
                                                      run=run)
            for batch in iter_val():
                batch.to(self.device_name)
                yield batch.doc_ids, model(*batch.features)
            return

        query_text, = query_data.values()
        doc_ids = list(doc_data)
        for offset in range(0, len(doc_ids), self.batch_size):
            batch_ids = doc_ids[offset:offset + self.batch_size]
            pairs = [(query_text, doc_data[doc_id]) for doc_id in batch_ids]
            with self.tokenizer_lock:
                features = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt')
            logits = model(**features.to(self.device_name)).logits
            yield batch_ids, logits[:, 0]

    def compute_scores_from_raw_override(self, query, docs):
        print('Processing query:', query.id, query.text, '# of docs: ', len(docs))

        query_data = {query.id: self.handle_case(query.text)}
        # Run maps queries to arrays of document IDs see iter_valid_records (train_model.py)
        run = {query.id: {e.id : 0 for e in docs}}

        doc_data = {}
        for e in docs:
            doc_data[e.id] = self.handle_case(e.text)

        model_qty = len(self.model_list)
        # Initialize the return dictionary: for each document ID, a zero-element array of the size # of models.
        sample_ret = {e.id : [0.] * model_qty for e in docs}

        if doc_data:
            with torch.no_grad(), self.autocast():
                for model_id, (model, tokenizer) in enumerate(self.model_list):
                    for doc_ids, scores in self.score_batches(model, tokenizer, query_data, doc_data, run):
                        assert len(scores) == len(doc_ids)
                        for did, score in zip(doc_ids, scores.tolist()):
                            if self.debug_print:
                                print('model id:', model_id, 'score & doc. id:', score, did, doc_data[did])
                            sample_ret[did][model_id] = score

        if self.debug_print:
            print('All scores:', sample_ret)

        return sample_ret


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='A ranking server.')

    add_model_init_basic_args(
        parser, add_device_name=True, add_init_model_weights=False, mult_model=True,
        model_list_help='legacy files, local FlexNeuCORE export directories, or trusted Hugging Face owner/name IDs',
    )

    parser.add_argument('--debug_print', action='store_true',
                        help='Provide debug output')

    parser.add_argument('--batch_size', metavar='batch size',
                        default=DEFAULT_VAL_BATCH_SIZE, type=int,
                        help='batch size')

    parser.add_argument('--port', metavar='server port',
                        required=True, type=int,
                        help='Server port')

    parser.add_argument('--host', metavar='server host',
                        default='127.0.0.1', type=str,
                        help='server host addr to bind the port')

    parser.add_argument('--keep_case', action='store_true',
                        help='no lower-casing')

    parser.add_argument('--multi_threaded', action='store_true',
                        help='Allow concurrent scoring across client connections (may increase GPU memory use)')

    # parser.add_argument('--cand_score_weight', metavar='candidate provider score weight',
    #                     type=float, default=0.0,
    #                     help='a weight of the candidate generator score used to combine it with the model score.')


    args = parser.parse_args()

    print(args)

    model_list = []
    lengths = None
    for name in args.init_model_list:
        print('Loading model from:', name)
        try:
            scoring_model, max_query_len, max_doc_len = load_scoring_model(name)
        except Exception as exc:
            parser.exit(1, f'Error loading model {name}: {exc}\n')

        model_lengths = (max_query_len, max_doc_len)
        if lengths is None:
            lengths = model_lengths
        elif lengths != model_lengths:
            parser.exit(1, f'Inconsistent query/document length limits for model {name}: '
                           f'expected {lengths}, got {model_lengths}\n')
        model_list.append(scoring_model)

    all_max_query_len, all_max_doc_len = lengths
    print(f'Max query/document lengths: {all_max_query_len}/{all_max_doc_len}, keep case? {args.keep_case}')


    multi_threaded = args.multi_threaded
    start_query_server(args.host, args.port, multi_threaded, RankQueryHandler(model_list=model_list,
                                                                              amp=args.amp,
                                                                              keep_case=args.keep_case,
                                                                              batch_size=args.batch_size,
                                                                              debug_print=args.debug_print,
                                                                              device_name=args.device_name,
                                                                              max_query_len=all_max_query_len,
                                                                              max_doc_len=all_max_doc_len,
                                                                              #cand_score_weight=args.cand_score_weight,
                                                                              exclusive=not multi_threaded))
