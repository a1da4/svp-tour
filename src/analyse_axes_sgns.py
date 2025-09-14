import argparse
import pickle
from typing import Dict, List

import numpy as np
from scipy.stats import skew


def load_target_words(target_path: str) -> List[str]:
    """load target words
    :param target_path: str, path to target words
    :return: List[str]
    """
    target_words = []
    with open(target_path) as fp:
        for line in fp:
            word = line.strip()
            target_words.append(word)

    return target_words


def obtain_axis2words(WV: np.array, word2id: Dict[str, int], k: int = 5):
    """obtain axis2words for each time period
    :param WV: np.array, [V, D] dim
    :param word2id: Dict[str, int]
    :param k: int
    :return: Dict[int, List[str]]
    """
    axes = WV.T
    id2word = {word_id: word for word, word_id in word2id.items()}
    D = len(axes)
    axis2words = {}
    for axis_id in range(D):
        axis = axes[axis_id]
        topk_word_ids = np.argsort(-1 * axis)[:k]
        axis2words[axis_id] = [id2word[word_id] for word_id in topk_word_ids]

    return axis2words


def analyse_axes_sgns(
    WV: np.array, word2id: Dict[str, int], target_words: List[str], k: int = 5
):
    """analyse top-1 axis for each target word
    :param WV: np.array, [V * 2, D] dim
    :param word2id: Dict[str, int]
    :param target_words: List[str]
    :param k: int
    """
    V = len(word2id)
    T = WV.shape[0] // V
    D = WV.shape[1]
    WV = WV * np.sign(skew(WV, axis=0))
    norms = np.linalg.norm(WV, axis=1, keepdims=True)
    WV /= norms

    WV_T = np.split(WV, T)
    word2result: Dict[str, List[str]] = {}

    for time_id, WV_t in enumerate(WV_T):
        axis2words = obtain_axis2words(WV_t, word2id, k)
        axis2vec = np.zeros([D, D])
        with open(f"result_axis2words_t{time_id + 1}.tsv", "w") as fp:
            fp.write("axis\twords\n")
            for axis, words in axis2words.items():
                words_t = "\t".join(words)
                fp.write(f"{axis}\t{words_t}\n")

                ids = [word2id[word] for word in words]
                vecs = WV_t[ids, :]
                axis2vec[axis] += vecs.mean(axis=0)
        np.save(f"axis2vec_t{time_id + 1}", axis2vec)

        for target_word in target_words:
            vector = WV_t[word2id[target_word]]
            axis_id = np.argsort(-1 * vector)[:1][0]
            result = "\t".join(axis2words[axis_id])

            if target_word not in word2result:
                word2result[target_word] = []
            word2result[target_word].append(f"{time_id}\t{axis_id}\t{result}")

    with open("result_analyse_axes_sgns.tsv", "w") as fp:
        fp.write("word\ttime\taxis\twords\n")
        for target_word in word2result.keys():
            for result in word2result[target_word]:
                fp.write(f"{target_word}\t{result}\n")

    word2id_global = {}
    for t in range(T):
        for word, word_id in word2id.items():
            word2id_global[f"{word}_t{t+1}"] = word_id + V * t

    axis2words = obtain_axis2words(WV, word2id_global, k)
    axis2vec = np.zeros([D, D])
    with open("result_axis2words_global.tsv", "w") as fp:
        fp.write("axis\twords\n")
        for axis, words in axis2words.items():
            _words = "\t".join(words)
            fp.write(f"{axis}\t{_words}\n")

            ids = [word2id_global[word] for word in words]
            vecs = WV[ids, :]
            axis2vec[axis] += vecs.mean(axis=0)

    np.save("axis2vec_global", axis2vec)


def preprocess_vecmat(WV: np.array) -> np.array:
    WV = WV * np.sign(skew(WV, axis=0))
    norms = np.linalg.norm(WV, axis=1, keepdims=True)
    WV /= norms

    return WV


def analyse_axes_sgns_separate(
    WV_t1: np.array, 
    WV_t2: np.array,
    word2id: Dict[str, int], 
    target_words: List[str], 
    k: int = 5,
):
    """analyse top-1 axis for each target word
    :param WV_t1/2: np.array, [V, D] dim
    :param word2id: Dict[str, int]
    :param target_words: List[str]
    :param k: int
    """
    assert WV_t1.shape[0] == WV_t2.shape[0]
    assert WV_t1.shape[1] == WV_t2.shape[1]

    V = len(word2id)
    D = WV_t1.shape[1]

    WV_t1 = preprocess_vecmat(WV_t1)
    WV_t2 = preprocess_vecmat(WV_t2)
    word2result: Dict[str, List[str]] = {}

    for time_id, WV_t in enumerate([WV_t1, WV_t2]):
        axis2words = obtain_axis2words(WV_t, word2id, k)
        axis2vec = np.zeros([D, D])
        with open(f"result_axis2words_separateICA_t{time_id + 1}.tsv", "w") as fp:
            fp.write("axis\twords\n")
            for axis, words in axis2words.items():
                words_t = "\t".join(words)
                fp.write(f"{axis}\t{words_t}\n")

                ids = [word2id[word] for word in words]
                vecs = WV_t[ids, :]
                axis2vec[axis] += vecs.mean(axis=0)
        np.save(f"axis2vec_t{time_id + 1}", axis2vec)

        for target_word in target_words:
            vector = WV_t[word2id[target_word]]
            axis_id = np.argsort(-1 * vector)[:1][0]
            result = "\t".join(axis2words[axis_id])

            if target_word not in word2result:
                word2result[target_word] = []
            word2result[target_word].append(f"{time_id}\t{axis_id}\t{result}")

    with open("result_analyse_separateICA_axes_sgns.tsv", "w") as fp:
        fp.write("word\ttime\taxis\twords\n")
        for target_word in word2result.keys():
            for result in word2result[target_word]:
                fp.write(f"{target_word}\t{result}\n")


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decomposed_wordvec_path", help="decomposed sgns")
    parser.add_argument("--decomposed_wordvec_t1_path", help="decomposed sgns")
    parser.add_argument("--decomposed_wordvec_t2_path", help="decomposed sgns")
    parser.add_argument("--word2id_path", help="word2id.pkl path")
    parser.add_argument("--target_path", help="target words")
    parser.add_argument(
        "--k", type=int, default=5, help="number of words to represent axis"
    )

    args = parser.parse_args()

    target_words = load_target_words(args.target_path)
    word2id = pickle.load(open(args.word2id_path, "rb"))

    if args.decomposed_wordvec_path:
        WV = np.load(args.decomposed_wordvec_path)
        analyse_axes_sgns(WV, word2id, target_words, args.k)
    elif args.decomposed_wordvec_t1_path and args.decomposed_wordvec_t2_path:
        WV_t1 = np.load(args.decomposed_wordvec_t1_path)
        WV_t2 = np.load(args.decomposed_wordvec_t2_path)
        analyse_axes_sgns_separate(WV_t1, WV_t2, word2id, target_words, args.k)
    else:
        parser.print_help()


if __name__ == "__main__":
    cli_main()
