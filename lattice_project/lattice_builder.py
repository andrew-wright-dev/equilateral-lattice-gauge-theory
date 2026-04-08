"""FCC lattice construction and sparse Laplacian matrix builder."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import lil_matrix, csr_matrix


def build_fcc_lattice(N, logger=None):
    """
    Build FCC lattice with N unit cells per side.
    Total nodes = 4 * N^3 (4 atoms per FCC unit cell).
    Uses periodic boundary conditions via cKDTree boxsize parameter.

    Returns:
        positions: (N_nodes, 3) array of node coordinates
        neighbours: list of lists, each containing indices of 12 nearest neighbours
        N_nodes: total number of nodes
    """
    a = 1.0  # lattice constant (dimensionless)

    # FCC basis vectors within unit cell
    basis = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]) * a

    # Build all positions using vectorised grid
    ix, iy, iz = np.mgrid[0:N, 0:N, 0:N]
    cells = np.column_stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64) * a

    # Tile cells for each basis vector
    positions = np.vstack([cells + b for b in basis])
    N_nodes = len(positions)

    if logger:
        logger.info(f"FCC lattice: N={N}, nodes={N_nodes}, box_size={N*a}")

    # Find 12 nearest neighbours using periodic KDTree
    nn_dist = a / np.sqrt(2)  # FCC nearest-neighbour distance
    tol = 0.1 * nn_dist
    box_size = N * a

    # cKDTree with boxsize handles periodic boundary conditions automatically
    tree = cKDTree(positions, boxsize=box_size)

    # Query all points at once for efficiency
    all_nb_lists = tree.query_ball_point(positions, nn_dist + tol)

    neighbours = []
    for i in range(N_nodes):
        # Remove self from neighbour list, keep exactly 12
        nbs = sorted(j for j in all_nb_lists[i] if j != i)
        neighbours.append(nbs[:12])

    # Validate neighbour counts
    nb_counts = np.array([len(nb) for nb in neighbours])
    if logger:
        logger.info(
            f"Neighbour counts: min={nb_counts.min()}, max={nb_counts.max()}, "
            f"mean={nb_counts.mean():.1f}, all_12={np.sum(nb_counts == 12)}/{N_nodes}"
        )

    if nb_counts.min() < 12:
        n_bad = np.sum(nb_counts < 12)
        msg = f"WARNING: {n_bad} nodes have fewer than 12 neighbours"
        if logger:
            logger.warning(msg)
        else:
            print(msg)

    return positions, neighbours, N_nodes


def build_laplacian_sparse(neighbours, N_nodes, logger=None):
    """
    Build sparse Laplacian matrix for vectorised wave equation evolution.

    L[i,i] = -coordination (number of neighbours)
    L[i,j] = +1 for each neighbour j

    So L @ u gives the discrete Laplacian: sum_j(u_j - u_i) for each node i.

    Returns:
        L: scipy CSR sparse matrix of shape (N_nodes, N_nodes)
    """
    L = lil_matrix((N_nodes, N_nodes), dtype=np.float64)

    for i in range(N_nodes):
        n_nb = len(neighbours[i])
        L[i, i] = -n_nb
        for j in neighbours[i]:
            L[i, j] = 1.0

    L_csr = csr_matrix(L)

    if logger:
        logger.info(f"Sparse Laplacian: shape={L_csr.shape}, nnz={L_csr.nnz}, "
                     f"density={L_csr.nnz / (N_nodes**2):.6f}")

    return L_csr


def select_sample_nodes(N_nodes, M=50):
    """
    Select M evenly-spaced node indices for time series recording.
    With periodic boundary conditions all nodes are equivalent,
    so uniform spacing gives representative sampling.
    """
    indices = np.linspace(0, N_nodes - 1, M, dtype=int)
    return indices.tolist()
