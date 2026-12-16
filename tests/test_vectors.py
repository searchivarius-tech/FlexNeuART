import io
import struct
import unittest

import numpy as np
import torch

from flexneuart.io.pack import (DenseVector, SparseVector, pack_dense_batch, pack_sparse_vect,
                                pack_vector, read_json_from_bin, unpack_dense_vect,
                                unpack_sparse_vect, write_vector_record)


class VectorTest(unittest.TestCase):
    def test_dense(self):
        values = [1.5, -2, 0]
        expected = struct.pack('<Ifff', 0, *values)
        for data in (values, tuple(values), np.array(values), torch.tensor(values)):
            self.assertEqual(pack_vector(DenseVector(data)), expected)
        for batch in (np.array([values]), torch.tensor([values])):
            self.assertEqual(pack_dense_batch(batch), [expected])
        self.assertEqual(unpack_dense_vect(expected), values)
        for invalid in ([], [[1], [2]], np.zeros((1, 2)), torch.zeros(2, 1)):
            with self.assertRaises(ValueError):
                DenseVector(invalid)

    def test_sparse(self):
        expected = struct.pack('<IIIfIf', 1, 2, 2, -1.5, 9, 4)
        for data in ({9: 4, 2: -1.5}, [(9, 4), (2, -1.5)], [np.int64(2), -1.5, 9, 4]):
            self.assertEqual(pack_sparse_vect(data), expected)
            self.assertEqual(pack_vector(SparseVector(data)), expected)
        self.assertEqual(list(unpack_sparse_vect(expected).items()), [(2, -1.5), (9, 4)])
        self.assertEqual(unpack_sparse_vect(pack_sparse_vect([])), {})
        for invalid in ([1], [2, 1, 2, 3], [(2, 1), (2, 3)], {-1: 1},
                        {2**31: 1}, {1.5: 2}, {True: 1}, {'3': 2}):
            with self.assertRaises(ValueError):
                SparseVector(invalid)

    def test_records(self):
        stream = io.BytesIO()
        dense = DenseVector([3, 4])
        sparse = SparseVector({42: 10})
        for key in ('q', 'd'):
            write_vector_record(dict(DOCNO=key, dense=dense, sparse=sparse, raw=b'\xff\x00'), stream)
        stream.seek(0)
        for key in ('q', 'd'):
            row = read_json_from_bin(stream)
            self.assertEqual(row['DOCNO'], key)
            self.assertEqual(row['raw'], b'\xff\x00')
            self.assertEqual(unpack_dense_vect(row['dense']), [3, 4])
            self.assertEqual(unpack_sparse_vect(row['sparse']), {42: 10})
        self.assertIsNone(read_json_from_bin(stream))
        with self.assertRaises(ValueError):
            write_vector_record({'dense': dense}, stream)
        with self.assertRaises(TypeError):
            write_vector_record(dict(DOCNO='q', text='query'), stream)

    def test_invalid_payloads(self):
        with self.assertRaises(ValueError):
            unpack_dense_vect(pack_sparse_vect([]))
        with self.assertRaises(ValueError):
            unpack_sparse_vect(pack_sparse_vect({1: 1})[:-1])
