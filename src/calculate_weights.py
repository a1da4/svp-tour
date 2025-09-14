import argparse
import logging
import pickle
from typing import Dict, List
from tqdm import tqdm

import numpy as np

from utils_vec import *


def calculate_weights_scd(
    gold_path: str,
    word2id_path: str,
    word2vec_jointica_path: str,
    word2vec_separateica_pathes: List[str],
    stat_path_t1: str,
    stat_path_t2: str,
    output: str = "test",
):

    logging.info("[calculate_weights_scd] load gold ...")
    word2gold = {}
    with open(gold_path) as fp:
        for line in fp:
            word, gold = line.strip().split("\t")
            """
            if is_contextualised:
                word = word.split("_")[0]
            """
            word2gold[word] = float(gold)

    if word2id_path and (word2vec_jointica_path or word2vec_separateica_pathes):
        has_decomposed = True
        word2id = pickle.load(open(word2id_path, "rb"))
        if word2vec_jointica_path:
            WV_decomposed = np.load(word2vec_jointica_path)
            WV_decomposed_t1, WV_decomposed_t2 = np.split(WV_decomposed, 2)
            is_jointica = True
        else:
            WV_decomposed_t1 = np.load(word2vec_separateica_pathes[0])
            WV_decomposed_t2 = np.load(word2vec_separateica_pathes[1])
            is_jointica = False

    else:
        has_decomposed = False
        logging.info("[calculate_weights_scd] load vectors ...")
        if stat_path_t1 and stat_path_t2:
            vecs_mat_t1, vecs_mat_t2, word2id = load_stat_models_scd(
                stat_path_t1, stat_path_t2
            )
        else:
            print(
                "[calculate_weights_scd] ArgumentError",
            )
            exit()

        logging.info("[calculate_weights_scd] obtain (t1+t2) vector matrix ...")
        vecs_mat = np.vstack([vecs_mat_t1, vecs_mat_t2])
        assert vecs_mat_t1.shape[0] + vecs_mat_t2.shape[0] == vecs_mat.shape[0]
        assert vecs_mat_t1.shape[1] == vecs_mat_t2.shape[1] == vecs_mat.shape[1]

        logging.info("[calculate_weights_scd] conduct matrix decomposition ...")
        vecs_mat_decomposed, _, skewness_axes = decompose_skewness(
            vecs_mat, conduct_ica=True
        )
        sorted_axis_ids = np.argsort(skewness_axes * -1)

        np.save(f"{output}_scd_stat_decomposed", vecs_mat_decomposed)
        np.save(
            f"{output}_scd_stat_decomposed_sort-skew",
            vecs_mat_decomposed[sorted_axis_ids],
        )
        np.save(f"{output}_scd_stat_skewness", skewness_axes)
        pickle.dump(word2id, open(f"{output}_scd_stat_word2id.pkl", "wb"))
        np.save(f"{output}_scd_stat_word2vec_t1", vecs_mat_t1)
        np.save(f"{output}_scd_stat_word2vec_t2", vecs_mat_t2)

        logging.info("[calculate_weights_scd] relocate t1, t2 vectors ...")
        WV_decomposed_t1, WV_decomposed_t2 = np.split(vecs_mat_decomposed, 2)

    logging.info("[calculate_weights_scd] evaluate (full - {i}) performance ...")
    D = WV_decomposed_t1.shape[1]
    if has_decomposed:
        # calculate match(kNN)
        score_full, _ = evaluate_scd_match(
            WV_decomposed_t1,
            WV_decomposed_t2,
            word2id,
            word2gold,
            None,
            None,
            1000,
            None,
        )
        weights = np.zeros([D])
        for d in tqdm(range(D)):
            score_wo_d, _ = evaluate_scd_match(
                WV_decomposed_t1,
                WV_decomposed_t2,
                word2id,
                word2gold,
                None,
                None,
                1000,
                d,
            )
            weights[d] = score_full - score_wo_d

        np.save(f"{output}_scd_stat_weight_match", weights)

        if is_jointica:
            # calculate cos
            score_full, _ = evaluate_scd_cos(
                WV_decomposed_t1,
                WV_decomposed_t2,
                word2id,
                word2gold,
                None,
                None,
                100,
                None,
            )
            weights = np.zeros([D])
            for d in tqdm(range(D)):
                score_wo_d, _ = evaluate_scd_cos(
                    WV_decomposed_t1,
                    WV_decomposed_t2,
                    word2id,
                    word2gold,
                    None,
                    None,
                    100,
                    d,
                )
                weights[d] = score_full - score_wo_d

            np.save(f"{output}_scd_stat_weight_cos", weights)

    else:
        # calculate cos
        score_full, _ = evaluate_scd_cos(
            WV_decomposed_t1,
            WV_decomposed_t2,
            word2id,
            word2gold,
            None,
            None,
            100,
            None,
        )
        weights = np.zeros([D])
        for d in tqdm(range(D)):
            score_wo_d, _ = evaluate_scd_cos(
                WV_decomposed_t1,
                WV_decomposed_t2,
                word2id,
                word2gold,
                None,
                None,
                100,
                d,
            )
            weights[d] = score_full - score_wo_d

        np.save(f"{output}_scd_stat_weight", weights)

    return weights


def cli_main():
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(
        dest="task",
        help="Choose a task to run, temporal scd (SCD)",
    )

    parser_scd = subparsers.add_parser("scd", help="run temporal scd (SCD)")
    parser_scd.add_argument("--gold_path", help="path to gold file (graded.txt)")
    parser_scd.add_argument(
        "--word2id_path", help="path to word2id (static, word2id.pkl)"
    )
    parser_scd.add_argument(
        "--word2vec_jointica_path",
        help="path to decomposed word2vector (static, word2vec.npy)",
    )
    parser_scd.add_argument(
        "--word2vec_separateica_pathes",
        nargs=2,
        help="path to decomposed word2vector (static, word2vec.npy)",
    )
    parser_scd.add_argument(
        "--stat_path_t1", help="path to word2vector (non-contextual, .txt)"
    )
    parser_scd.add_argument(
        "--stat_path_t2", help="path to word2vector (non-contextual, .txt)"
    )
    parser_scd.add_argument("--output", default="test", help="output name")

    args = parser.parse_args()

    if args.task == "scd":
        calculate_weights_scd(
            args.gold_path,
            args.word2id_path,
            args.word2vec_jointica_path,
            args.word2vec_separateica_pathes,
            args.stat_path_t1,
            args.stat_path_t2,
            args.output,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    cli_main()
