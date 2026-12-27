"""Replay the scenario RNG and independently check raw estimates against each truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .replay import archived
from .run import OUTPUT, fingerprint
from .scenario import simulate
from .summarize import WORKLOADS, read_results


def regenerate(job):
    name, index = job
    if name == "matlab":
        inputs, truth = archived(index)
    else:
        inputs, truth = simulate(529031 + index, name)
    poses = np.stack(list(truth.states.values()))
    counts = [len(z.measurements) for z in inputs]
    return fingerprint(inputs), poses, counts


def verify(jobs):
    saved = read_results()
    with ProcessPoolExecutor(jobs) as pool:
        for name, families in WORKLOADS.items():
            source = "isolated" if name == "literal" else name
            family = "ek" if "ek" in families else families[0]
            with np.load(OUTPUT / f"{name}_{family}.npz") as f:
                hashes = f["inputs"]
            cases = pool.map(
                regenerate, [(source, i + 1) for i in range(len(hashes))], chunksize=5
            )
            for i, (digest, truth, counts) in enumerate(cases):
                assert digest == hashes[i], (name, i)
                for method, rows in saved[name].items():
                    if i >= len(rows):
                        continue
                    data = rows[i]
                    delta = data[:, :5] - truth
                    position = np.hypot(delta[:, 0], delta[:, 1])
                    heading = np.abs(np.rad2deg(np.angle(np.exp(1j * delta[:, 3]))))
                    errors = np.column_stack((position, heading, abs(delta[:, 4])))
                    np.testing.assert_allclose(data[:, 5:8], errors, atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(data[:, 14], counts)
                    # GOSPA(2,20,2): each surplus or missing object costs 200 m².
                    assert np.all(data[:, 8:10] ** 2 + 1e-8 >= 200 * abs(data[:, 10:12] - 4)), (
                        method,
                        i,
                    )
            print(name, len(hashes), "input sequences and pose errors verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    verify(parser.parse_args().jobs)
