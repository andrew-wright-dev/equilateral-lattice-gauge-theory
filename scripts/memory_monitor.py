"""RAM monitoring for lattice simulation."""

import sys


def get_ram_usage_mb():
    """Get current process RAM usage in MB."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        # Fallback: rough estimate from sys.getsizeof won't work well,
        # so return 0 and rely on estimation instead
        return 0.0


def estimate_memory_mb(N):
    """Estimate total memory needed for FCC lattice simulation with N unit cells per side."""
    N_nodes = 4 * N**3

    # Field arrays: u, u_prev, u_next, laplacian result, nonlinear term
    arrays = 5
    array_mem = N_nodes * arrays * 8 / 1e6  # float64

    # Sparse Laplacian: ~13 entries per row (12 neighbours + diagonal)
    # Each entry: 8 bytes (float64 value) + 4 bytes (int32 index)
    sparse_mem = N_nodes * 13 * 12 / 1e6

    # Neighbour list during construction: N_nodes * 12 * 4 bytes
    nb_mem = N_nodes * 12 * 4 / 1e6

    # Time series recording: 50 sample nodes * 16384 steps * 8 bytes
    ts_mem = 50 * 16384 * 8 / 1e6

    # Overhead (Python interpreter, scipy, numpy internals)
    overhead = 200  # MB

    total = array_mem + sparse_mem + nb_mem + ts_mem + overhead
    return total


def check_ram_limit(limit_gb):
    """Check if current RAM usage is below the limit.
    Returns (is_ok, usage_mb, limit_mb).
    """
    usage = get_ram_usage_mb()
    limit_mb = limit_gb * 1024
    return usage < limit_mb, usage, limit_mb


def print_memory_table():
    """Print memory estimates for various lattice sizes."""
    ram_limit_gb = 24
    print(f"{'N':>5} {'Nodes':>12} {'Memory (MB)':>12} {'Status':>15}")
    print("-" * 50)
    for N in [10, 20, 30, 40, 50, 60, 80, 100]:
        mem = estimate_memory_mb(N)
        nodes = 4 * N**3
        status = "OK" if mem < ram_limit_gb * 1024 else "EXCEEDS LIMIT"
        print(f"{N:>5} {nodes:>12,} {mem:>12.0f} {status:>15}")


if __name__ == "__main__":
    print_memory_table()
