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
import struct
from collections.abc import Mapping
from numbers import Integral

import bson

from flexneuart.config import DOCID_FIELD, MAX_INT32


# '<' stands for Little-endian
ENDIANNES_TYPE = '<'
PACKED_TYPE_DENSE = 0
PACKED_TYPE_SPARSE = 1


def dense_vect_pack_mask(dim):
    """Generate a packing mask for an integer + floating point array (little endian layout).

    :param dim:     dimensionality
    :return:        packing mask
    """
    # The endianness mark applies to the whole string (Python docs are unclear about this, but we checked this out
    # using real examples)
    return f'{ENDIANNES_TYPE}I{dim}f'


def pack_dense_batch(data):
    """Pack a batch of dense vectors.

    :param data: a PyTorch tensor or a numpy 2d array
    :return: a list of byte arrays where each array represents one dense vector
    """
    if hasattr(data, 'cpu'):
        data = data.cpu()
    bqty, dim = data.shape

    mask = dense_vect_pack_mask(dim)

    return [struct.pack(mask, PACKED_TYPE_DENSE, *list(data[i])) for i in range(bqty)]


class DenseVector:
    """A packed, unnormalized 1-D embedding for queries and binary records."""

    def __init__(self, values):
        if isinstance(values, (str, bytes, Mapping)) or getattr(values, 'ndim', 1) != 1:
            raise ValueError('Expected a one-dimensional dense vector')
        if hasattr(values, 'tolist'):
            values = values.tolist()
        if len(values) == 0:
            raise ValueError('Dense vectors cannot be empty')
        try:
            self.packed = struct.pack(dense_vect_pack_mask(len(values)), PACKED_TYPE_DENSE, *values)
        except struct.error as exc:
            raise ValueError('Expected a one-dimensional sequence of numbers') from exc


def pack_sparse_vect(vect):
    """Pack a mapping, sequence of (id, value) pairs or flat alternating IDs and values."""
    if isinstance(vect, Mapping):
        pairs = vect.items()
    else:
        entries = list(vect)
        if entries and not isinstance(entries[0], (tuple, list)):
            if len(entries) % 2:
                raise ValueError('Expected alternating sparse IDs and values')
            pairs = zip(entries[::2], entries[1::2])
        else:
            pairs = entries

    by_id = {}
    for idx, value in pairs:
        if isinstance(idx, bool) or not isinstance(idx, Integral) or not 0 <= idx <= MAX_INT32:
            raise ValueError(f'Invalid sparse coordinate ID: {idx!r}')
        if idx in by_id:
            raise ValueError(f'Duplicate sparse coordinate ID: {idx}')
        by_id[idx] = value

    # Java computes sparse dot products by merging two sorted ID sequences.
    result = bytearray(struct.pack('<II', PACKED_TYPE_SPARSE, len(by_id)))
    for idx in sorted(by_id):
        result.extend(struct.pack('<If', idx, by_id[idx]))
    return bytes(result)


class SparseVector:
    """A packed, unnormalized sparse embedding with strictly increasing IDs."""

    def __init__(self, values):
        self.packed = pack_sparse_vect(values)


def pack_vector(value):
    """Return a vector's binary payload, also accepting already packed bytes."""
    if isinstance(value, (DenseVector, SparseVector)):
        return value.packed
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f'Expected DenseVector, SparseVector or binary data, got {type(value)}')


def unpack_dense_vect(data):
    """Decode a packed dense vector to a list of floats."""
    if len(data) < 8 or len(data) % 4 or unpack_int(data[:4]) != PACKED_TYPE_DENSE:
        raise ValueError('Invalid packed dense vector')
    return list(struct.unpack_from(f'<{len(data) // 4 - 1}f', data, 4))


def unpack_sparse_vect(data):
    """Decode a packed sparse vector to a dictionary of coordinate weights."""
    if (len(data) < 8 or unpack_int(data[:4]) != PACKED_TYPE_SPARSE
            or len(data) != 8 + 8 * unpack_int(data[4:8])):
        raise ValueError('Invalid packed sparse vector')
    result = {}
    for idx, value in struct.iter_unpack('<If', data[8:]):
        if idx > MAX_INT32 or idx in result:
            raise ValueError(f'Invalid or duplicate sparse coordinate ID: {idx}')
        result[idx] = value
    return result


def write_vector_record(record, out_file):
    """Write DOCNO and named binary fields to QuestionFields.bin or AnswerFields.bin."""
    if not isinstance(record.get(DOCID_FIELD), str):
        raise ValueError(f'Expected a string {DOCID_FIELD}')
    fields = {key: pack_vector(value) for key, value in record.items() if key != DOCID_FIELD}
    write_json_to_bin({DOCID_FIELD: record[DOCID_FIELD], **fields}, out_file)


def unpack_int(b):
    """Just unpack an integer value"""
    assert len(b) == 4
    return struct.unpack(f'{ENDIANNES_TYPE}I', b)[0]


def read_and_unpack_int(f):
    return unpack_int(f.read(4))


def read_ascii_str(f):
    id_len = read_and_unpack_int(f)
    b = struct.unpack(''.join(['s'] * id_len), f.read(id_len))
    return ''.join(c.decode() for c in b)


def write_json_to_bin(data_elem, out_file):
    """Convert a json entry to a BSON format and write it to a file.

    :param data_elem: an input JSON dictionary.
    :param out_file: an output file (should be binary writable)
    """
    assert type(data_elem) == dict

    bson_data = bson.dumps(data_elem)
    out_file.write(struct.pack(f'{ENDIANNES_TYPE}I', len(bson_data)))
    out_file.write(bson_data)


def read_json_from_bin(inp_file):
    """Read a BSON entry (previously written by write_json_to_bin) from a
       file.

    :param input file  (should be binary read-only)
    :param a parased JSON entry or None when we reach the end of file.
    """
    data_len_packed = inp_file.read(4)
    rqty = len(data_len_packed)
    if rqty == 0:
        return None
    assert rqty == 4, f"possibly corrputed/truncated file, asked to read 4 bytes, but read {rqty}"
    data_len = struct.unpack(f'{ENDIANNES_TYPE}I', data_len_packed)[0]
    data_packed = inp_file.read(data_len)
    assert len(data_packed) == data_len, "possibly truncated file, not enough input data to read BSON entry"
    return bson.loads(data_packed)
