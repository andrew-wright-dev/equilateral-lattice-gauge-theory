"""Nonlinear wave equation evolution on lattice using Stormer-Verlet integration."""

import os
import time
import numpy as np


def evolve_step(u, u_prev, L_sparse, dt, coupling, lam, mu, damping):
    """
    Single fully-vectorised evolution step (Stormer-Verlet / leapfrog).

    Equation:
        d^2u/dt^2 = c^2 * L@u + lambda*u^3 + mu*u^5 - gamma*du/dt

    Discretised:
        u_next = 2*u - u_prev + dt^2 * acceleration - damping*(u - u_prev)

    Args:
        u: current displacement field (N_nodes,)
        u_prev: previous displacement field (N_nodes,)
        L_sparse: sparse Laplacian matrix (N_nodes x N_nodes)
        dt: timestep
        coupling: c^2 coupling strength
        lam: cubic self-interaction coefficient (lambda)
        mu: quintic self-interaction coefficient
        damping: damping coefficient (gamma)

    Returns:
        u_next: next displacement field (N_nodes,)
    """
    laplacian = L_sparse.dot(u)
    acceleration = coupling * laplacian + lam * (u * u * u) + mu * (u * u * u * u * u)
    u_next = 2.0 * u - u_prev + dt * dt * acceleration - damping * (u - u_prev)
    return u_next


def compute_energy(u, u_prev, L_sparse, dt, coupling, lam, mu):
    """
    Compute total energy of the system.

    H = KE + PE_harmonic + PE_nonlinear
    KE = 0.5 * sum(v^2)
    PE_harmonic = -0.5 * coupling * u^T @ L @ u  (positive since L is neg-semidef)
    PE_nonlinear = (lam/4) * sum(u^4) + (mu/6) * sum(u^6)
    """
    v = (u - u_prev) / dt
    KE = 0.5 * np.sum(v * v)
    PE_harmonic = -0.5 * coupling * np.dot(u, L_sparse.dot(u))
    PE_nonlinear = (lam / 4.0) * np.sum(u ** 4) + (mu / 6.0) * np.sum(u ** 6)
    return KE + PE_harmonic + PE_nonlinear


def evolve_simulation(L_sparse, N_nodes, sample_indices, params, logger=None):
    """
    Run full simulation: transient phase + recording phase.

    Args:
        L_sparse: sparse Laplacian matrix
        N_nodes: number of lattice nodes
        sample_indices: list of node indices to record time series
        params: dict with keys:
            dt, coupling, lambda, mu, damping, seed, amplitude,
            total_steps, fft_n, ram_limit_gb, checkpoint_dir, checkpoint_interval
        logger: optional logging.Logger

    Returns:
        time_series: (M, fft_n) array of recorded displacements, or None if unstable
    """
    dt = params['dt']
    coupling = params['coupling']
    lam = params['lambda']
    mu = params['mu']
    damping = params['damping']
    seed = params['seed']
    amplitude = params['amplitude']
    total_steps = params['total_steps']
    fft_n = params['fft_n']
    checkpoint_dir = params.get('checkpoint_dir', 'checkpoints')
    checkpoint_interval = params.get('checkpoint_interval', 1800)  # seconds
    ram_limit_gb = params.get('ram_limit_gb', 24)

    transient_steps = total_steps - fft_n
    M = len(sample_indices)
    sample_arr = np.array(sample_indices)

    # Initialise: random Gaussian displacement, zero initial velocity
    rng = np.random.RandomState(seed)
    u = rng.randn(N_nodes) * amplitude
    u_prev = u.copy()

    # Pre-allocate time series buffer
    time_series = np.zeros((M, fft_n), dtype=np.float64)

    last_checkpoint_time = time.time()
    rec_step = 0

    for step in range(total_steps):
        # Evolve one step
        u_next = evolve_step(u, u_prev, L_sparse, dt, coupling, lam, mu, damping)
        u_prev = u
        u = u_next

        # Recording phase: capture sample node displacements
        if step >= transient_steps:
            time_series[:, rec_step] = u[sample_arr]
            rec_step += 1

        # Stability checks every 1000 steps
        if step > 0 and step % 1000 == 0:
            max_u = np.max(np.abs(u))

            # Check for numerical blowup
            if max_u > 1e6:
                if logger:
                    logger.warning(f"    Step {step}: UNSTABLE max|u|={max_u:.2e}, aborting run")
                return None

            # Check for NaN/Inf
            if np.any(np.isnan(u)) or np.any(np.isinf(u)):
                if logger:
                    logger.warning(f"    Step {step}: NaN/Inf detected, aborting run")
                return None

            # RAM check (only if psutil available)
            from memory_monitor import check_ram_limit
            ok, usage_mb, limit_mb = check_ram_limit(ram_limit_gb)
            if usage_mb > 0 and not ok:
                if logger:
                    logger.warning(
                        f"    Step {step}: RAM limit exceeded "
                        f"({usage_mb:.0f}/{limit_mb:.0f} MB), saving checkpoint and aborting"
                    )
                _save_checkpoint(u, u_prev, step, params, checkpoint_dir)
                return None

            # Progress logging every 10000 steps
            if step % 10000 == 0 and logger:
                energy = compute_energy(u, u_prev, L_sparse, dt, coupling, lam, mu)
                phase = "transient" if step < transient_steps else "recording"
                logger.debug(
                    f"    Step {step}/{total_steps} [{phase}]: "
                    f"max|u|={max_u:.4f}, energy={energy:.4f}"
                )

        # Periodic checkpoint save
        now = time.time()
        if now - last_checkpoint_time > checkpoint_interval:
            _save_checkpoint(u, u_prev, step, params, checkpoint_dir)
            last_checkpoint_time = now
            if logger:
                logger.info(f"    Checkpoint saved at step {step}")

    return time_series


def _save_checkpoint(u, u_prev, step, params, checkpoint_dir):
    """Save simulation state to checkpoint file."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    lam = params['lambda']
    mu = params['mu']
    seed = params['seed']
    filepath = os.path.join(
        checkpoint_dir,
        f"checkpoint_lam{lam}_mu{mu}_seed{seed}.npz"
    )
    np.savez_compressed(
        filepath,
        u=u, u_prev=u_prev, step=step,
        lam=lam, mu=mu, seed=seed,
        dt=params['dt'], coupling=params['coupling'],
        damping=params['damping'],
    )
