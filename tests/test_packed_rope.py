"""No model weights required. Run with python -m unittest discover -s tests."""

import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from flux3_mlx import dit


def item(count, tag):
    ids = np.zeros((count, 4), dtype=np.float32)
    ids[:, 1] = np.arange(count) // 3 * 0.5
    ids[:, 2] = np.arange(count) % 3 * 0.5
    ids[:, 3] = tag
    return mx.zeros((count, 1)), ids


class PackedRopeTest(unittest.TestCase):
    def check_tables(self, samples):
        # Input order is text, reference, image. The single stream visits image, reference, text per sample.
        ordered = [part[1] for text, ref, image in samples for part in (image, ref, text) if part is not None]
        expected = dit.rope_cos_sin(np.concatenate(ordered))
        packed = dit.pack(samples)
        for actual, reference in zip(packed.single_rope, expected, strict=True):
            self.assertEqual(actual.dtype, mx.float32)
            self.assertEqual(actual.shape, reference.shape)
            np.testing.assert_array_equal(
                np.asarray(actual).view(np.uint32), np.asarray(reference).view(np.uint32)
            )

    def test_text_to_image(self):
        self.check_tables([[item(80, 5), None, item(256, 0)]])

    def test_multiple_references(self):
        first, second = item(7, -1), item(13, -2)
        ref = (mx.concatenate([first[0], second[0]]), np.concatenate([first[1], second[1]]))
        self.check_tables([[item(80, 2), ref, item(15, 0)]])

    def test_cfg_different_prompt_lengths(self):
        image, ref = item(12, 0), item(9, -1)
        self.check_tables([[item(80, 1), ref, image], [item(160, 2), ref, image]])

    def test_ragged_batch_with_empty_reference_slices(self):
        self.check_tables(
            [
                [item(5, 1), None, item(12, 0)],
                [item(7, 2), item(6, -1), item(9, 0)],
                [item(4, 3), None, item(8, 0)],
            ]
        )

    def test_only_one_trigonometric_pass_per_token(self):
        with patch.object(dit, "rope_cos_sin", wraps=dit.rope_cos_sin) as build:
            dit.pack([[item(80, 1), item(19, -1), item(64, 0)]])
        self.assertEqual(sum(call.args[0].shape[0] for call in build.call_args_list), 80 + 19 + 64)


if __name__ == "__main__":
    unittest.main()
