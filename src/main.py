import argparse
import logging
import pickle

import lkh
import numpy as np
from scipy.spatial.distance import cosine

from utils_lkh import *
from utils_vec import postprocess_weights


def solve(solver_path: str, weight_mat: np.ndarray):

    problem_str = write_tsplib(weight_mat)
    logging.info("[solve] problem_str: {problem_str}")

    problem = lkh.LKHProblem.parse(problem_str)
    logging.info("[solve] problem: {problem}")

    result = lkh.solve(solver_path, problem=problem, max_trials=10000, runs=10)

    return result


def calculate_weight_mat(
    axes2vec: np.ndarray, task_weights: np.ndarray, alpha: float
) -> np.ndarray:
    """calculate weight matrix
    :param axes2vec: [D, D] dim
    :param task_weights: [D] dim
    :param alpha: float
    :return: weight_mat, np.ndarray
    """
    weight_mat_task = np.abs(task_weights[:, np.newaxis] - task_weights)
    logging.info(f"[calculate_weight_mat] weight_mat_task: {weight_mat_task.shape}")
    logging.info(
        f"[calculate_weight_mat] weight_mat_task (orig): [{weight_mat_task.min()}, {weight_mat_task.max()}]"
    )
    weight_mat_task = postprocess_weights(weight_mat_task)
    logging.info(
        f"[calculate_weight_mat] weight_mat_task (processed): [{weight_mat_task.min()}, {weight_mat_task.max()}]"
    )
    _dots = np.dot(axes2vec, axes2vec.T)
    _norms = np.linalg.norm(axes2vec, axis=1)
    _norms_product = np.outer(_norms, _norms)
    weight_mat_axes = 1 - _dots / _norms_product
    logging.info(f"[calculate_weight_mat] weight_mat_axes: {weight_mat_axes.shape}")
    logging.info(
        f"[calculate_weight_mat] weight_mat_axes (orig): [{weight_mat_axes.min()}, {weight_mat_axes.max()}]"
    )
    weight_mat_axes = postprocess_weights(weight_mat_axes)
    logging.info(
        f"[calculate_weight_mat] weight_mat_axes (processed): [{weight_mat_axes.min()}, {weight_mat_axes.max()}]"
    )

    weight_mat = alpha * weight_mat_task + (1 - alpha) * weight_mat_axes

    return weight_mat


def main(
    solver_path: str,
    computed_weight_path: str,
    axis2vec_path: str,
    alpha: float = 0.5,
    output: str = "test",
):
    """conduct svp-tour
    :param solver_path: str, path to the LKH solver
    :param computed_weight_path: str, path to the calculated (task-aware) weight
    :param axis2vec_path: str, path to the axis2vec.npy
    """
    logging.basicConfig(level=logging.INFO, filename="tour_info.log")

    task_weights = np.load(computed_weight_path)
    weight_mat = calculate_weight_mat(axes2vec, task_weights, alpha)

    result = solve(solver_path, weight_mat)

    np.save(f"{output}_scd_tour", np.array(result))


def cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver_path", help="path to the LKH solver (LKH-3.0.11/LKH)")
    parser.add_argument(
        "--computed_weight_path",
        help="path to the calculated (task-based) weight (.npy)",
    )
    parser.add_argument("--axis2vec_path", help="path to the axis2vec.npy")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="hyperparameter for considering task aware weight",
    )
    parser.add_argument("--output", default="test", help="output name")

    args = parser.parse_args()

    main(
        args.solver_path,
        args.computed_weight_path,
        args.axis2vec_path,
        args.alpha,
        args.output,
    )


if __name__ == "__main__":
    cli_main()
    """
    solver_path = "/work/LKH-3.0.11/LKH"
    sim_mat = np.array([[0, 29, 20, 21, 16],
                        [29, 0, 15, 17, 28],
                        [20, 15, 0, 18, 23],
                        [21, 17, 18, 0, 11],
                        [16, 28, 23, 11, 0]])

    result = solve(solver_path, sim_mat)
    print(result)
    
    """
