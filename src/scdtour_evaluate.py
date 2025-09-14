import argparse
import pickle
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.stats import skew

from analyse_axes_sgns import obtain_axis2words
from axis_selection import select_axis
from utils_vec import *


def axistour_evaluate(
    WV_t1: np.ndarray,
    WV_t2: np.ndarray,
    word2id: Dict[str, int],
    word2gold: Dict[str, float],
    is_ica_joint: bool = True,
    use_axis_selection: bool = True,
    k: int = 10,
    l: int = 100,
    output: str = "test",
) -> None:
    assert WV_t1.shape[0] == WV_t2.shape[0]
    assert WV_t1.shape[1] == WV_t2.shape[1]
    D = WV_t1.shape[1]
    N = max(k, l)

    axis2words_t1: Dict[int, List[str]] = obtain_axis2words(WV_t1, word2id, N)
    axis2words_t2: Dict[int, List[str]] = obtain_axis2words(WV_t2, word2id, N)

    if not use_axis_selection:
        spr_match_raw, spr_match_axis = evaluate_scd_match(
            WV_t1, WV_t2, word2id, word2gold, axis2words_t1, axis2words_t2, l
        )
    else:
        spr_match_raw, spr_match_axis = None, None

    if is_ica_joint:
        if use_axis_selection:
            word2axes_t1 = select_axis(WV_t1, word2id, alpha=0.05, is_bc=False)
            word2axes_t2 = select_axis(WV_t2, word2id, alpha=0.05, is_bc=False)
        else:
            word2axes_t1, word2axes_t2 = None, None
        spr_cos_raw, spr_cos_axis = evaluate_scd_cos(
            WV_t1,
            WV_t2,
            word2id,
            word2gold,
            axis2words_t1,
            axis2words_t2,
            word2axes_t1,
            word2axes_t2,
            k,
        )
    else:
        spr_cos_raw, spr_cos_axis = None, None

    with open("result.tsv", "a") as fp:
        fp.write(
            f"{output}\t{spr_match_raw}\t{spr_match_axis}\t{spr_cos_raw}\t{spr_cos_axis}\n"
        )


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decomposed_wordvec_path", help="decomposed sgns")
    parser.add_argument("--decomposed_wordvec_t1_path", help="decomposed sgns")
    parser.add_argument("--decomposed_wordvec_t2_path", help="decomposed sgns")
    parser.add_argument("--word2id_path", help="word2id.pkl path")
    parser.add_argument("--gold_path", help="target words and gold score")
    parser.add_argument(
        "--use_axis_selection", action="store_true", help="use axis selection"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="number of words to represent axis (create axis-level vector)",
    )
    parser.add_argument(
        "--l",
        type=int,
        default=100,
        help="number of words to represent axis (calculate word-level match ratio)",
    )
    parser.add_argument("--output", default="test", help="output name")

    args = parser.parse_args()

    word2id = pickle.load(open(args.word2id_path, "rb"))
    word2gold = {}
    with open(args.gold_path) as fp:
        for line in fp:
            word, gold = line.strip().split("\t")
            word2gold[word] = float(gold)

    if args.decomposed_wordvec_path:
        WV = np.load(args.decomposed_wordvec_path)
        WV = WV * np.sign(skew(WV, axis=0))
        WV_t1, WV_t2 = np.split(WV, 2)
        axistour_evaluate(
            WV_t1,
            WV_t2,
            word2id,
            word2gold,
            is_ica_joint=True,
            use_axis_selection=args.use_axis_selection,
            k=args.k,
            l=args.l,
            output=args.output,
        )
    elif args.decomposed_wordvec_t1_path and args.decomposed_wordvec_t2_path:
        WV_t1 = np.load(args.decomposed_wordvec_t1_path)
        WV_t2 = np.load(args.decomposed_wordvec_t2_path)
        WV_t1 = WV_t1 * np.sign(skew(WV_t1, axis=0))
        WV_t2 = WV_t2 * np.sign(skew(WV_t2, axis=0))
        axistour_evaluate(
            WV_t1,
            WV_t2,
            word2id,
            word2gold,
            is_ica_joint=False,
            use_axis_selection=args.use_axis_selection,
            k=args.k,
            l=args.l,
            output=args.output,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    cli_main()
