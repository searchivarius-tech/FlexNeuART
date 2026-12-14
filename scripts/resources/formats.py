"""Encode collection files as JSONL and restore their native formats."""

import bz2
import gzip
import io
import json
from itertools import zip_longest
from pathlib import Path

from flexneuart import config as cfg


HF_ID_FIELDS = {"queries": cfg.QUERY_ID_FIELD, "documents": cfg.DOC_ID_FIELD}


def open_text(path, mode):
    path = Path(path)
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix, open)
    return opener(path, mode + "t", encoding=cfg.DEFAULT_ENCODING)


def read_rows(path):
    with open_text(path, "r") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    count = 0
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed, \
            io.TextIOWrapper(compressed, encoding=cfg.DEFAULT_ENCODING) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    if not count:
        raise ValueError(f"No rows produced for {path.name}")


BITEXT_COLUMNS = (cfg.BITEXT_ANSWER_FIELD, cfg.BITEXT_QUESTION_FIELD)


def bitext_names(field):
    if not isinstance(field, str) or not field or Path(field).name != field:
        raise ValueError(f"Expected a bitext field name, got {field!r}")
    return (cfg.BITEXT_ANSWER_PREFIX + field, cfg.BITEXT_QUESTION_PREFIX + field)


def bitext_rows(answer, question):
    with answer.open(encoding=cfg.DEFAULT_ENCODING) as answers, question.open(encoding=cfg.DEFAULT_ENCODING) as questions:
        for number, lines in enumerate(zip_longest(answers, questions), 1):
            if None in lines:
                longer = question if lines[0] is None else answer
                raise ValueError(f"{longer}: unmatched bitext line {number}")
            yield {key: line.rstrip("\n") for key, line in zip(BITEXT_COLUMNS, lines)}


def restore_bitext(source, answer, question):
    with open_text(source, "r") as rows, answer.open("w", encoding=cfg.DEFAULT_ENCODING, newline="\n") as answers, \
            question.open("w", encoding=cfg.DEFAULT_ENCODING, newline="\n") as questions:
        count = 0
        for count, line in enumerate(rows, 1):
            row = json.loads(line)
            for key, stream in zip(BITEXT_COLUMNS, (answers, questions)):
                value = row.get(key) if isinstance(row, dict) else None
                if not isinstance(value, str) or "\n" in value or "\r" in value:
                    raise ValueError(f"{source}: bitext row {count} requires a single-line string for {key}")
                stream.write(value + "\n")
        if not count:
            raise ValueError(f"{source}: empty bitext corpus")


def projected_columns(kind, fields):
    id_column = HF_ID_FIELDS[kind]
    if id_column in fields:
        raise ValueError(f"{id_column!r} is reserved for the published {kind} identifier")
    return list(dict.fromkeys([id_column, *(field for field in fields if field != cfg.DOCID_FIELD)]))


def projected_rows(path, columns):
    id_column, *fields = columns
    for row in read_rows(path):
        native_id = row.get(cfg.DOCID_FIELD)
        if not isinstance(native_id, str) or not native_id:
            raise ValueError(f"{path}: {cfg.DOCID_FIELD} must be a nonempty string")
        yield {id_column: native_id, **{field: row[field] for field in fields}}


def all_projected_rows(path, kind, exported):
    id_column = HF_ID_FIELDS[kind]
    for row in read_rows(path):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected a JSON object")
        native_id = row.pop(cfg.DOCID_FIELD, None)
        if not isinstance(native_id, str) or not native_id:
            raise ValueError(f"{path}: {cfg.DOCID_FIELD} must be a nonempty string")
        if id_column in row:
            raise ValueError(f"{path}: {id_column!r} is reserved for the published identifier")
        exported.update(row)
        yield {id_column: native_id, **row}


def restore_projected_rows(source, target, id_column):
    with open_text(target, "w") as dst:
        for row in read_rows(source):
            if id_column in row:
                if cfg.DOCID_FIELD in row:
                    raise ValueError(f"{source}: ambiguous identifiers {id_column} and {cfg.DOCID_FIELD}")
                row[cfg.DOCID_FIELD] = row.pop(id_column)
            native_id = row.get(cfg.DOCID_FIELD)
            if not isinstance(native_id, str) or not native_id:
                raise ValueError(f"{source}: expected a nonempty {id_column} or {cfg.DOCID_FIELD} string")
            dst.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def tabular_rows(path, kind):
    with open_text(path, "r") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                if kind == "training_text":
                    item_type, item_id, value = line.rstrip("\r\n").split("\t", 2)
                    if item_type not in (cfg.DATA_TYPE_QUERY, cfg.DATA_TYPE_DOC):
                        raise ValueError(f"unknown training record type {item_type!r}")
                    yield {cfg.TRAINING_TYPE_FIELD: item_type, cfg.TRAINING_ID_FIELD: item_id, cfg.TEXT_FIELD_NAME: value}
                elif kind == "training_pairs":
                    qid, docid, *score = line.split()
                    if len(score) > 1:
                        raise ValueError("expected two or three columns")
                    yield {cfg.QUERY_ID_FIELD: qid, cfg.DOC_ID_FIELD: docid,
                           cfg.SCORE_FIELD: float(score[0]) if score else None}
                elif kind == "qrels":
                    qid, iteration, docid, grade = line.split()
                    yield {cfg.QUERY_ID_FIELD: qid, cfg.ITERATION_FIELD: iteration, cfg.DOC_ID_FIELD: docid,
                           cfg.RELEVANCE_FIELD: float(grade)}
                else:
                    qid, iteration, docid, rank, score, tag = line.split()
                    yield {cfg.QUERY_ID_FIELD: qid, cfg.ITERATION_FIELD: iteration, cfg.DOC_ID_FIELD: docid,
                           cfg.RANK_FIELD: int(rank), cfg.SCORE_FIELD: float(score), cfg.TAG_FIELD: tag}
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error


def restore_jsonl(source, target, kind):
    if kind in HF_ID_FIELDS:
        restore_projected_rows(source, target, HF_ID_FIELDS[kind])
        return
    if kind == "training_triples":
        with open_text(source, "r") as src, open_text(target, "w") as dst:
            for line in src:
                dst.write(line)
        return

    columns = {
        "qrels": (cfg.QUERY_ID_FIELD, cfg.ITERATION_FIELD, cfg.DOC_ID_FIELD, cfg.RELEVANCE_FIELD),
        "runs": (cfg.QUERY_ID_FIELD, cfg.ITERATION_FIELD, cfg.DOC_ID_FIELD, cfg.RANK_FIELD, cfg.SCORE_FIELD, cfg.TAG_FIELD),
        "training_pairs": (cfg.QUERY_ID_FIELD, cfg.DOC_ID_FIELD, cfg.SCORE_FIELD),
        "training_text": (cfg.TRAINING_TYPE_FIELD, cfg.TRAINING_ID_FIELD, cfg.TEXT_FIELD_NAME),
    }
    delimiter = "\t" if kind.startswith("training_") else " "
    with open_text(target, "w") as stream:
        for row in read_rows(source):
            if kind == "qrels" and float(row[cfg.RELEVANCE_FIELD]).is_integer():
                row[cfg.RELEVANCE_FIELD] = int(row[cfg.RELEVANCE_FIELD])
            values = (row[key] for key in columns[kind])
            stream.write(delimiter.join(str(value) for value in values if value is not None) + "\n")


def triplet_rows(root, item, epochs, negatives, seed):
    from scripts.data_convert.biencoder.sbert.triplets import iter_triplets

    queries, docs = {}, {}
    for source in item["datafiles"]:
        for row in tabular_rows(root / source, "training_text"):
            texts = queries if row[cfg.TRAINING_TYPE_FIELD] == cfg.DATA_TYPE_QUERY else docs
            texts[row[cfg.TRAINING_ID_FIELD]] = row[cfg.TEXT_FIELD_NAME]
    qrels, pairs = {}, {}
    for row in tabular_rows(root / item["qrels"], "qrels"):
        qrels.setdefault(row[cfg.QUERY_ID_FIELD], {})[row[cfg.DOC_ID_FIELD]] = row[cfg.RELEVANCE_FIELD]
    for row in tabular_rows(root / item["train_pairs"], "training_pairs"):
        pairs.setdefault(row[cfg.QUERY_ID_FIELD], {})[row[cfg.DOC_ID_FIELD]] = row[cfg.SCORE_FIELD] or 0.0
    for _, texts in iter_triplets(queries, docs, qrels, pairs, epochs, negatives, seed):
        yield texts
