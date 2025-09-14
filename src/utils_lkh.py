import numpy as np

def write_tsplib(sim_mat: np.ndarray) -> str:
    D = len(sim_mat)
    assert D == len(sim_mat[0])

    edge_weights = ""
    for rowId in range(D):
        edge_weight = ""
        for colId in range(D):
            edge_weight += f" {sim_mat[rowId][colId]}"
        edge_weights += f" {edge_weight}\n"

    tsplib = "NAME: svptour\n" \
                + "TYPE: TSP\n" \
                + f"DIMENSION: {D}\n" \
                + "EDGE_WEIGHT_TYPE: EXPLICIT\n" \
                + "EDGE_WEIGHT_FORMAT: FULL_MATRIX\n" \
                + "EDGE_WEIGHT_SECTION\n" \
                + f"{edge_weights}\n" \
                + "EOF"

    return tsplib

