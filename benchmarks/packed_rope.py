"""Measure Packed construction only, without weights. Run python -m benchmarks.packed_rope."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from flux3_mlx.autoencoder import latent_ids
from flux3_mlx.dit import MODES, Packed, rope_cos_sin
from flux3_mlx.pipeline import scaled_ids


class Baseline(Packed):
    """Packed before table reuse (felix-ab/flux3-mlx 33499d9)."""

    def __init__(self, data, ids, mode_indices):
        self.data, self.ids, self.mode_indices = data, ids, mode_indices
        self.rope = {m: rope_cos_sin(ids[m]) for m in MODES if ids[m].shape[0] > 0}
        order = []
        for s in range(self.num_samples):
            for m in MODES:
                a, b = mode_indices[m][s]
                if b > a:
                    order.append(ids[m][a:b])
        self.single_rope = rope_cos_sin(np.concatenate(order))


def inputs(side, references, cfg):
    image = scaled_ids(latent_ids(side // 16, side // 16))
    refs = np.tile(image, (references, 1))
    refs[:, 3] = -np.repeat(np.arange(1, references + 1), len(image))
    rows = {m: [] for m in MODES}
    indices = {m: [] for m in MODES}
    for length in [80, 320] if cfg else [320]:
        text = np.zeros((length, 4), dtype=np.float32)
        text[:, 3] = np.arange(length)
        for mode, ids in (("image", image), ("image_cond", refs), ("text", text)):
            start = indices[mode][-1][1] if indices[mode] else 0
            indices[mode].append((start, start + len(ids)))
            rows[mode].append(ids)
    return {}, {m: np.concatenate(rows[m]) for m in MODES}, indices


def timed(cls, args):
    mx.synchronize()
    start = perf_counter_ns()
    packed = cls(*args)
    mx.eval(*packed.single_rope, *(x for pair in packed.rope.values() for x in pair))
    mx.synchronize()
    return (perf_counter_ns() - start) / 1e6


def benchmark(args, warmup, repeats):
    before, after = Baseline(*args), Packed(*args)
    for x, y in zip(before.single_rope, after.single_rope, strict=True):
        np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))
    del before, after
    samples = {Baseline: [], Packed: []}
    for i in range(-warmup, repeats):
        for cls in (Packed, Baseline) if i % 2 else (Baseline, Packed):
            elapsed = timed(cls, args)
            if i >= 0:
                samples[cls].append(elapsed)
    old, new = samples[Baseline], samples[Packed]
    return {
        "tokens": sum(map(len, args[1].values())),
        "before_ms": median(old),
        "after_ms": median(new),
        "speedup": median(old) / median(new),
        "median_saved_ms": median(a - b for a, b in zip(old, new)),
        "raw_before_ms": old,
        "raw_after_ms": new,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    options = parser.parse_args()
    if options.warmup < 0 or options.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    cases = {
        "512": (512, 0, False),
        "1024": (1024, 0, False),
        "1024_edit": (1024, 1, False),
        "1024_cfg": (1024, 0, True),
    }
    results = {name: benchmark(inputs(*params), options.warmup, options.repeats) for name, params in cases.items()}
    print(
        json.dumps(
            {
                "scope": "Packed construction only",
                "system": platform.platform(),
                "device": str(mx.default_device()),
                "python": platform.python_version(),
                "mlx": mx.__version__,
                "numpy": np.__version__,
                **vars(options),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
