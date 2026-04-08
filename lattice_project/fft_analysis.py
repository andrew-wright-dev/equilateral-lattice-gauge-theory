"""FFT-based resonance detection and cross-node/cross-run consistency analysis."""

import numpy as np


def analyse_node(time_series, dt):
    """
    FFT a single node's time series and return frequency peaks.

    Uses Hanning window and parabolic interpolation for sub-bin accuracy.
    Peaks must be local maxima above 3% of the maximum spectral amplitude.

    Args:
        time_series: 1D array of displacements (fft_n samples)
        dt: timestep between samples

    Returns:
        peaks: list of (frequency, amplitude) tuples
    """
    N = len(time_series)
    window = np.hanning(N)
    windowed = time_series * window

    spectrum = np.abs(np.fft.rfft(windowed)) / N
    freqs = np.fft.rfftfreq(N, d=dt)

    # Threshold: 3% of maximum (excluding DC component)
    if len(spectrum) < 3:
        return []
    max_amp = np.max(spectrum[1:])
    if max_amp < 1e-15:
        return []
    threshold = 0.03 * max_amp

    peaks = []
    for i in range(2, len(spectrum) - 1):
        if (spectrum[i] > spectrum[i - 1] and
                spectrum[i] > spectrum[i + 1] and
                spectrum[i] > threshold):
            # Parabolic interpolation for sub-bin frequency accuracy
            alpha = np.log(spectrum[i - 1] + 1e-30)
            beta = np.log(spectrum[i] + 1e-30)
            gamma_val = np.log(spectrum[i + 1] + 1e-30)
            denom = alpha - 2.0 * beta + gamma_val
            if abs(denom) > 1e-30:
                p = 0.5 * (alpha - gamma_val) / denom
            else:
                p = 0.0
            df = freqs[1] - freqs[0]
            true_freq = freqs[i] + p * df
            true_amp = float(spectrum[i])
            if true_freq > 0:
                peaks.append((true_freq, true_amp))

    return peaks


def analyse_all_nodes(time_series_matrix, dt):
    """
    Run FFT analysis on all sample nodes.

    Args:
        time_series_matrix: (M, fft_n) array
        dt: timestep

    Returns:
        all_peaks: list of M lists, each containing (freq, amp) tuples
    """
    M = time_series_matrix.shape[0]
    all_peaks = []
    for k in range(M):
        peaks = analyse_node(time_series_matrix[k], dt)
        all_peaks.append(peaks)
    return all_peaks


def find_consistent_peaks(all_node_peaks, node_count, freq_tolerance=0.005,
                          node_threshold=0.3):
    """
    Find peaks that appear consistently across multiple nodes within a single run.

    A peak is 'consistent' if it appears in more than node_threshold fraction of nodes.
    Peaks are clustered by frequency within freq_tolerance (relative, i.e. +/-0.5%).

    Args:
        all_node_peaks: list of lists of (freq, amp) tuples, one per node
        node_count: total number of sample nodes (M)
        freq_tolerance: relative frequency tolerance for clustering (0.005 = 0.5%)
        node_threshold: minimum fraction of nodes a peak must appear in (0.3 = 30%)

    Returns:
        consistent: list of (avg_freq, avg_amp, consistency_ratio) tuples,
                    sorted by frequency
    """
    # Collect all peaks with node index
    all_peaks = []
    for node_idx, peaks in enumerate(all_node_peaks):
        for freq, amp in peaks:
            all_peaks.append((freq, amp, node_idx))

    if not all_peaks:
        return []

    # Sort by frequency
    all_peaks.sort(key=lambda x: x[0])

    # Cluster peaks by frequency
    clusters = []
    current_cluster = [all_peaks[0]]

    for i in range(1, len(all_peaks)):
        freq = all_peaks[i][0]
        cluster_center = np.mean([p[0] for p in current_cluster])
        if cluster_center > 1e-10 and abs(freq - cluster_center) / cluster_center < freq_tolerance:
            current_cluster.append(all_peaks[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [all_peaks[i]]
    clusters.append(current_cluster)

    # Filter: keep clusters appearing in >= threshold fraction of nodes
    consistent = []
    for cluster in clusters:
        unique_nodes = set(p[2] for p in cluster)
        consistency = len(unique_nodes) / node_count
        if consistency >= node_threshold:
            avg_freq = np.mean([p[0] for p in cluster])
            avg_amp = np.mean([p[1] for p in cluster])
            consistent.append((float(avg_freq), float(avg_amp), float(consistency)))

    # Sort by frequency
    consistent.sort(key=lambda x: x[0])
    return consistent


def find_stable_modes(runs_consistent_peaks, freq_tolerance=0.01, min_runs=2):
    """
    Find modes that are stable across multiple runs (same parameter set, different seeds).

    A mode is 'stable' if it appears in at least min_runs of the total runs.
    Modes are matched across runs by frequency within freq_tolerance (relative, +/-1%).

    Args:
        runs_consistent_peaks: list of lists, one per run.
            Each inner list contains (freq, amp, consistency) tuples.
        freq_tolerance: relative frequency tolerance for matching across runs
        min_runs: minimum number of runs a mode must appear in

    Returns:
        stable: list of (avg_freq, avg_amp, avg_consistency) tuples, sorted by frequency
    """
    if not runs_consistent_peaks:
        return []

    # Flatten with run index
    all_modes = []
    for run_idx, peaks in enumerate(runs_consistent_peaks):
        for freq, amp, consistency in peaks:
            all_modes.append((freq, amp, consistency, run_idx))

    if not all_modes:
        return []

    # Sort by frequency
    all_modes.sort(key=lambda x: x[0])

    # Cluster by frequency
    clusters = []
    current = [all_modes[0]]

    for i in range(1, len(all_modes)):
        center = np.mean([m[0] for m in current])
        freq = all_modes[i][0]
        if center > 1e-10 and abs(freq - center) / center < freq_tolerance:
            current.append(all_modes[i])
        else:
            clusters.append(current)
            current = [all_modes[i]]
    clusters.append(current)

    # Keep clusters appearing in >= min_runs different runs
    stable = []
    for cluster in clusters:
        runs_present = set(m[3] for m in cluster)
        if len(runs_present) >= min_runs:
            avg_freq = np.mean([m[0] for m in cluster])
            avg_amp = np.mean([m[1] for m in cluster])
            avg_consistency = np.mean([m[2] for m in cluster])
            stable.append((float(avg_freq), float(avg_amp), float(avg_consistency)))

    stable.sort(key=lambda x: x[0])
    return stable
