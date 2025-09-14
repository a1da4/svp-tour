import argparse

import numpy as np
from scipy.stats import skew
import heapq

from typing import Dict, List


def find_start_id(WV_axistour: np.array) -> np.array:
    """ find the best start position
    :param WV_axistour: np.array
    :return: WV_axistour (sorted)
    """
    V, D = WV_axistour.shape
    WV_axistour_normalised = WV_axistour / np.linalg.norm(
        WV_axistour, axis=1, keepdims=True
    )
    axis2vecs = []
    for axis in range(D):
        ids = np.argsort(WV_axistour_normalised[:, axis])[-10:]
        vecs = WV_axistour_normalised[ids]
        vec = np.mean(vecs, axis=0)
        axis2vecs.append(vec)

    axis2vecs.append(axis2vecs[0])
    sims = []
    for i in range(D):
        sim = (
            np.dot(axis2vecs[i], axis2vecs[i + 1])
            / np.linalg.norm(axis2vecs[i])
            / np.linalg.norm(axis2vecs[i + 1])
        )
        heapq.heappush(sims, (sim, i, i + 1))
    _, _, start_id = heapq.heappop(sims)

    WV_axistour_sorted = []
    for i in range(start_id, start_id + D):
        WV_axistour_sorted.append(WV_axistour[:, i % D])

    return np.stack(WV_axistour_sorted, axis=1)


def obtain_range(k: int, D: int) ->  List[List[int]]:
    """ obtain range
    :param k: int, target dimension
    :param D: int, given dimension
    :return: ranges
    """
    avg, rem = D // k, D % k

    ranges = []
    start = 0
    for i in range(k):
        end = start + avg - 1
        if i < rem:
            end += 1
        ranges.append((start, end + 1))
        start = end + 1

    return ranges


def axistour_dimred(WV_axistour: np.array, output: str = "test"):
    """ apply dimension reduction for AxisTour(ICA(WV))
    :param WV_axistour: np.array
    :param output: str
    """
    D = WV_axistour.shape[1]
    ks = []
    for d in [1, 2, 5, 10, 20, 50, 100, 200, 300]:
        if d >= D:
            break
        ks.append(d)

    WV_axistour = find_start_id(WV_axistour)
    np.save(f"{output}_axistour_full.npy", WV_axistour)
    skews = np.mean(WV_axistour**3, axis=0)
    print("skews (pre):", min(skews), max(skews))
    WV_axistour = WV_axistour * np.sign(skew(WV_axistour, axis=0))
    skews = np.mean(WV_axistour**3, axis=0)
    print("skews (fixed):", min(skews), max(skews))

    alpha_dict: Dict[str, float] = {
        "zero": 0.0,
        "curt": 1 / 3,
        "sqrt": 1 / 2,
        "one": 1.0,
    }

    for k in ks:
        for alpha_name, alpha in alpha_dict.items():
            ranges = obtain_range(k, D)

            axes_dimred = []
            for l, r in ranges:
                assert l < r
                _vec = WV_axistour[:, l:r]
                _skews = skews[l:r]

                R = (_skews**alpha).reshape(-1, 1)
                R = R / np.linalg.norm(R)

                axis_dimred = np.dot(_vec, R).flatten()
                axes_dimred.append(axis_dimred)

            WV_dimred = np.stack(axes_dimred, axis=1)
            np.save(f"{output}_axistour_alpha-{alpha_name}_d-{k}.npy", WV_dimred)


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decomposed_wordvec_path", help="decomposed sgns (.npy)")
    parser.add_argument("--tour_result_path", help="result of axistour (.npy)")
    parser.add_argument("--output", default="test", help="output name")

    args = parser.parse_args()

    WV = np.load(args.decomposed_wordvec_path)
    tour = np.load(args.tour_result_path)[0]

    WV_axistour = WV[:, tour - 1]

    axistour_dimred(WV_axistour, args.output)


if __name__ == "__main__":
    cli_main()
