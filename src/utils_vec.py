from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.stats import skew, spearmanr, zscore
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import StandardScaler


def load_stat_model(sgns_path: str) -> Tuple[np.ndarray, Dict[str, int]]:
    """load statistic word embedding model (sgns)
    :param sgns_path: str
    :return:
     - vecs_mat: np.ndarray
     - word2id: Dict[str, int]
    """
    matrix_array = np.loadtxt(
        sgns_path,
        dtype=object,
        comments=None,
        delimiter=" ",
        skiprows=1,
        encoding="utf-8",
    )
    vecs_mat = matrix_array[:, 1:].astype(np.float32)
    word2id = {word: vecId for vecId, word in enumerate(matrix_array[:, 0].flatten())}

    return vecs_mat, word2id


def load_stat_models_scd(
    sgns_path_t1: str, sgns_path_t2: str
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """load static word embeddings (sgns) for scd task
    :param sgns_path_t1/t2: str
    :return:
     - vecs_mat_t1/t2: np.ndarray
     - word2id: Dict[str, int], shared vocabulary
    """
    vecs_mat_t1, word2id_t1 = load_stat_model(sgns_path_t1)
    vecs_mat_t2, word2id_t2 = load_stat_model(sgns_path_t2)

    shared_vocab = set(word2id_t1.keys()) & set(word2id_t2.keys())

    shared_vocab_ids_t1 = []
    shared_vocab_ids_t2 = []
    shared_word2id = {}
    for wordId, word in enumerate(list(shared_vocab)):
        shared_word2id[word] = wordId
        shared_vocab_ids_t1.append(word2id_t1[word])
        shared_vocab_ids_t2.append(word2id_t2[word])

    return (
        vecs_mat_t1[shared_vocab_ids_t1],
        vecs_mat_t2[shared_vocab_ids_t2],
        shared_word2id,
    )


def postprocess_weights(vals: np.ndarray) -> np.ndarray:
    """postprocess weights (spearman / accuracy / cos / l2)
    :param vals: np.ndarray, [D] or [D, D] dim
    :return: vals, normalised
    """
    np.fill_diagonal(vals, np.nan)

    min_val = np.nanmin(vals)
    # if vals.min() < 0:
    if min_val != 0:
        # vals = vals - vals.min()
        vals = vals - min_val
    max_val = np.nanmax(vals)
    # if vals.max() == 0:
    if max_val > 0:
        # return vals
        vals /= max_val

    # return vals / vals.max()
    np.fill_diagonal(vals, 0)

    return vals


def calculate_skewness(WV: np.ndarray) -> np.ndarray:
    """calculate skewness
    :param WV: np.ndarray
    :return: np.ndarray (WV.shape[1])
    """
    skewness = skew(WV)
    skewness = np.abs(skewness)
    skewness /= np.sum(skewness)

    return skewness


def sort_axis_skewness(
    WV: List[List[float]],
    dimension: int = None,
    return_skew: bool = False,
):
    """sort axis by skewness (for ICA)
    :param WV: np.array, [V*T, dim] dim
    :param dimension: int, dimension of decomposed
    :param return_skew: bool, return skewness or not
    :return:
    """
    WV_transformed = np.dot(WV, components.T)

    skewness = calculate_skewness(WV_transformed)

    if dimension is None:
        sorted_axis_ids = np.argsort(skewness * -1)
    else:
        sorted_axis_ids = np.argsort(skewness * -1)[:dimension]

    if return_skew:
        return sorted_axis_ids, skewness
    else:
        return sorted_axis_ids


def decompose_skewness(
    WV: List[List[float]],
    conduct_ica: bool = False,
) -> List[List[float]]:
    """decompose
    :param WV: numpy.array, [V, dim] dim
    :param conduct_ica: bool, conduct ICA instead of PCA
    :return:
     - WV_d: numpy.array, [V, dimension] dim
     - components: numpy.array [dimension, V] dim
     - weights_axes: numpy.array [dimension] dim
    """
    # scaler = StandardScaler()
    # WV = scaler.fit_transform(WV)
    rng = np.random.RandomState(42)
    pca_params = {"random_state": rng}
    pca = PCA(**pca_params)
    WV -= WV.mean(axis=0)
    WV_pca = pca.fit_transform(WV)
    WV_pca = WV_pca / WV_pca.std(axis=0)
    pca_components = pca.components_
    pca_weights_axes = pca.explained_variance_ratio_

    if conduct_ica:
        ica_params = {
            "n_components": None,
            "random_state": rng,
            "max_iter": 10000,
            "tol": 1e-10,
            "whiten": False,  # already whitened by PCA
        }

        ica = FastICA(**ica_params)
        ica.fit(WV_pca)
        R = ica.components_.T
        WV_ica = WV_pca @ R
        skewness = calculate_skewness(WV_ica)

        return WV_ica, R.T, skewness

    else:
        return WV_pca, components, pca_weights_axes


def process_each_axis(w2v):
    max_axis = np.max(w2v, axis=0)
    min_axis = np.min(w2v, axis=0)
    return (w2v - min_axis) / (max_axis - min_axis)


def standardize_each_axis(w2v):
    return zscore(w2v)


def get_vecs_by_label(vecs_instance, id2label, num_instance=50, label=True):
    vecs_label = np.zeros([num_instance, vecs_instance.shape[1]])
    id2label_filtered = {}
    target_label = "1" if label else "0"
    curr_id = 0
    for inst_id in id2label.keys():
        label = id2label[inst_id]
        if label == target_label:
            vecs_label[curr_id] = vecs_instance[inst_id]
            id2label_filtered[inst_id] = label
            curr_id += 1
            if curr_id == num_instance:
                break
    return vecs_label, id2label_filtered


def evaluate_scd(
    D: int,
    word2vecs_t1: Dict[str, np.ndarray],
    word2vecs_t2: Dict[str, np.ndarray],
    word2gold: Dict[str, float],
    word2axes_t1: Dict[str, List[int]] = None,
    word2axes_t2: Dict[str, List[int]] = None,
    ignore_dim: int = None,
) -> float:
    golds = []
    preds = []
    for word in word2gold.keys():
        golds.append(word2gold[word])
        vecs_t1 = word2vecs_t1[word]
        vecs_t2 = word2vecs_t2[word]

        mask = np.zeros(D, dtype=bool)
        if word2axes_t1 and word in word2axes_t1 and word2axes_t1[word]:
            mask[word2axes_t1[word]] = True
        if word2axes_t2 and word in word2axes_t2 and word2axes_t2[word]:
            mask[word2axes_t2[word]] = True

        if not mask.any():
            mask = np.ones(D, dtype=bool)

        if ignore_dim:
            mask[ignore_dim] = False

        # preds.append(np.mean(pairwise_distances(vecs_t1[:, mask], vecs_t2[:, mask])))
        preds.append(
            np.mean(
                pairwise_distances(vecs_t1[:, mask], vecs_t2[:, mask], metric="cosine")
            )
        )

    return spearmanr(golds, preds).statistic


def evaluate_scd_match(
    WV_t1: np.ndarray,
    WV_t2: np.ndarray,
    word2id: Dict[str, int],
    word2gold: Dict[str, float],
    axis2words_t1: Dict[int, List[str]],
    axis2words_t2: Dict[int, List[str]],
    l: int = 100,
    ignore_dim: int = None,
) -> Tuple[float, float]:

    preds = []
    golds = []
    mask = np.ones(WV_t1.shape[1], dtype=bool)
    if ignore_dim:
        mask[ignore_dim] = False
    for word, gold in word2gold.items():
        vec_t1 = WV_t1[word2id[word]]
        vec_t2 = WV_t2[word2id[word]]

        top_ids_t1 = np.argsort(
            pairwise_distances(vec_t1.reshape(1, -1)[:, mask], WV_t1[:, mask])[0]
        )[:l]
        top_ids_t2 = np.argsort(
            pairwise_distances(vec_t2.reshape(1, -1)[:, mask], WV_t2[:, mask])[0]
        )[:l]

        pred = len(set(top_ids_t1) & set(top_ids_t2)) / l
        preds.append(pred)
        golds.append(gold)

    spr_raw = spearmanr(golds, preds).statistic

    if axis2words_t1 and axis2words_t2:
        preds = []
        golds = []
        for word, gold in word2gold.items():
            vec_t1 = WV_t1[word2id[word]]
            vec_t2 = WV_t2[word2id[word]]

            axis_t1 = np.argsort(-1 * vec_t1)[:1][0]
            axis_t2 = np.argsort(-1 * vec_t2)[:1][0]
            if axis_t1 == ignore_dim:
                axis_t1 = np.argsort(-1 * vec_t1)[:1][1]
            if axis_t2 == ignore_dim:
                axis_t2 = np.argsort(-1 * vec_t2)[:1][1]

            words_t1 = axis2words_t1[axis_t1][:l]
            words_t2 = axis2words_t2[axis_t2][:l]

            pred = len(set(words_t1) & set(words_t2)) / l
            preds.append(pred)
            golds.append(gold)

        spr_axis = spearmanr(golds, preds).statistic
    else:
        spr_axis = None

    return spr_raw, spr_axis


def _obtain_word2vecs(
    WV: np.ndarray, word2id: Dict[str, int], word2gold: Dict[str, float]
) -> Dict[str, np.ndarray]:
    """reformat WV into evaluate_scd()
    :param WV: np.ndarray
    :param word2id: Dict[str, int]
    :param word2gold: Dict[str, float]
    :return: word2vecs: Dict[str, np.ndarray]
    """
    word2vecs = {}
    for word in word2gold.keys():
        word2vecs[word] = np.array([WV[word2id[word]]])

    return word2vecs


def evaluate_scd_cos(
    WV_t1: np.ndarray,
    WV_t2: np.ndarray,
    word2id: Dict[str, int],
    word2gold: Dict[str, float],
    axis2words_t1: Dict[int, List[str]],
    axis2words_t2: Dict[int, List[str]],
    word2axes_t1: Dict[str, List[int]] = None,
    word2axes_t2: Dict[str, List[int]] = None,
    k: int = 10,
    ignore_dim: int = None,
) -> Tuple[float, float]:

    d = WV_t1.shape[1]
    word2vecs_t1_raw = _obtain_word2vecs(WV_t1, word2id, word2gold)
    word2vecs_t2_raw = _obtain_word2vecs(WV_t2, word2id, word2gold)

    spr_raw = evaluate_scd(
        d,
        word2vecs_t1_raw,
        word2vecs_t2_raw,
        word2gold,
        word2axes_t1,
        word2axes_t2,
        ignore_dim,
    )

    if word2axes_t1 or word2axes_t2:
        spr_axis = None
    elif axis2words_t1 and axis2words_t2:
        word2vecs_t1_axis = {}
        word2vecs_t2_axis = {}
        for word in word2gold.keys():
            vec_t1 = WV_t1[word2id[word]]
            vec_t2 = WV_t2[word2id[word]]

            axis_t1 = np.argsort(-1 * vec_t1)[:1][0]
            axis_t2 = np.argsort(-1 * vec_t2)[:1][0]

            ids_t1 = [word2id[word] for word in axis2words_t1[axis_t1][:k]]
            ids_t2 = [word2id[word] for word in axis2words_t2[axis_t2][:k]]

            vecs_t1_axis = WV_t1[ids_t1, :]
            vecs_t2_axis = WV_t2[ids_t2, :]

            vec_t1_axis = vecs_t1_axis.mean(axis=0)
            vec_t2_axis = vecs_t2_axis.mean(axis=0)

            word2vecs_t1_axis[word] = np.array([vec_t1_axis])
            word2vecs_t2_axis[word] = np.array([vec_t2_axis])

        spr_axis = evaluate_scd(
            d, word2vecs_t1_axis, word2vecs_t2_axis, word2gold, ignore_dim
        )
    else:
        spr_axis = None

    return spr_raw, spr_axis
