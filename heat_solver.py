#!/usr/bin/env python3
"""
heat_solver.py
==============

1‑D heat‑equation solver using the explicit FTCS scheme.

The script reads simulation parameters from a JSON configuration file,
writes the temperature field to a CSV file and (optionally) visualises
the result with Matplotlib.

Typical usage
-------------
::

    python heat_solver.py config.json -o temperature.csv

The module is deliberately small and pure‑Python so that it can be
imported in notebooks or other projects without side effects.
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Helper / visualisation functions
# ----------------------------------------------------------------------
def plot_snapshot(u_grid: np.ndarray, x: np.ndarray, cfg: dict,
                  step: int = -1) -> None:
    """
    Plot a single temperature snapshot.

    Parameters
    ----------
    u_grid : numpy.ndarray
        2‑D array ``(n_time, nx)`` containing the temperature field.
    x : numpy.ndarray
        Spatial coordinates of length ``nx``.
    cfg : dict
        Configuration dictionary (see :func:`load_config`).
    step : int, optional
        Index of the time level to plot. ``-1`` selects the last saved step
        (default).

    Notes
    -----
    The time value shown in the legend is reconstructed from the
    configuration, i.e. ``output_interval`` and ``nt``.
    """
    # Derive the time vector that matches the stored snapshots.
    dt_out = cfg["T"] / cfg["nt"] * cfg.get("output_interval", 1)
    t_vec = np.arange(0.0, cfg["T"] + dt_out, dt_out)
    t = t_vec[step]

    plt.figure()
    plt.plot(x, u_grid[step], label=f"t = {t:.3f} s")
    plt.xlabel("x [m]")
    plt.ylabel("Temperature")
    plt.title("Temperature snapshot")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_solution(u_grid: np.ndarray, x: np.ndarray, cfg: dict) -> None:
    """
    Visualise the whole 1‑D solution as a time‑vs‑space heat‑map.

    Parameters
    ----------
    u_grid : numpy.ndarray
        2‑D array ``(n_time, nx)`` with temperature values.
    x : numpy.ndarray
        Spatial coordinates.
    cfg : dict
        Configuration dictionary.

    See also
    --------
    :func:`plot_snapshot` – for a single‑time‑step line plot.
    """
    dt_out = cfg["T"] / cfg["nt"] * cfg.get("output_interval", 1)
    t_vec = np.arange(0.0, cfg["T"] + dt_out, dt_out)

    plt.figure(figsize=(8, 4))
    cs = plt.contourf(x, t_vec, u_grid, levels=50, cmap="viridis")
    plt.colorbar(cs, label="Temperature")

    plt.xlabel("x  [m]")
    plt.ylabel("time  [s]")

    title = (
        f"1‑D Heat Equation – L={cfg['L']} m, α={cfg['alpha']:.1e} m²/s, "
        f"t={cfg['T']:.2f} s, nx={cfg['nx']}, nt={cfg['nt']}"
    )
    plt.title(title, fontsize=12)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Core functionality
# ----------------------------------------------------------------------
def load_config(path: Path) -> dict:
    """
    Load and validate a JSON configuration file.

    Parameters
    ----------
    path : pathlib.Path
        Path to the JSON file.

    Returns
    -------
    dict
        Dictionary with the configuration entries, all numeric values
        converted to ``float`` or ``int``.

    Raises
    ------
    KeyError
        If any of the required keys is missing.
    json.JSONDecodeError
        If the file is not valid JSON (e.g. contains comments).

    Notes
    -----
    Required keys are:

    ``L, T, nx, nt, alpha, bc_left, bc_right, initial``

    Additional optional keys are documented in the module docstring.
    """
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    required = {
        "L", "T", "nx", "nt", "alpha",
        "bc_left", "bc_right", "initial"
    }
    missing = required - cfg.keys()
    if missing:
        raise KeyError(f"Missing configuration entries: {missing}")

    # Convert numeric entries to the correct Python type.
    cfg["L"] = float(cfg["L"])
    cfg["T"] = float(cfg["T"])
    cfg["nx"] = int(cfg["nx"])
    cfg["nt"] = int(cfg["nt"])
    cfg["alpha"] = float(cfg["alpha"])
    return cfg


def initial_condition(x: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Build the initial temperature distribution.

    Parameters
    ----------
    x : numpy.ndarray
        Spatial grid points.
    cfg : dict
        Configuration dictionary – the key ``initial`` controls the shape.

    Returns
    -------
    numpy.ndarray
        Temperature values at ``t = 0``.

    Raises
    ------
    ValueError
        If ``cfg["initial"]`` is not one of the supported specifications.

    Supported specifications
    -------------------------
    * **scalar** – a constant temperature across the domain.
    * **list of two numbers** – linear interpolation from left to right.
    * **"sin"** – sine wave ``amp * sin(π x / L)``; optional ``initial_amp``.
    """
    typ = cfg["initial"]
    if isinstance(typ, (int, float)):
        return np.full_like(x, float(typ))
    if isinstance(typ, list) and len(typ) == 2:
        a, b = map(float, typ)
        return a + (b - a) * x / cfg["L"]
    if typ == "sin":
        amp = float(cfg.get("initial_amp", 1.0))
        return amp * np.sin(np.pi * x / cfg["L"])
    raise ValueError("Unsupported initial condition specification.")


def apply_boundary(u: np.ndarray, cfg: dict) -> None:
    """
    Enforce Dirichlet boundary conditions.

    Parameters
    ----------
    u : numpy.ndarray
        Temperature field (modified in‑place).
    cfg : dict
        Must contain ``bc_left`` and ``bc_right``.
    """
    u[0] = float(cfg["bc_left"])
    u[-1] = float(cfg["bc_right"])


def solve_heat(cfg: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Integrate the heat equation in time using the FTCS scheme.

    Parameters
    ----------
    cfg : dict
        Full configuration dictionary.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(u_grid, x)`` where

        * ``u_grid`` – array of shape ``(n_output, nx)`` containing the
          temperature at each saved time level.
        * ``x`` – the spatial grid (length ``nx``).

    Raises
    ------
    ValueError
        If the CFL condition ``r = α Δt / Δx²`` exceeds 0.5 (explicit FTCS
        becomes unstable).

    Notes
    -----
    The method is first‑order in time and second‑order in space.
    """
    L, T, nx, nt, alpha = (cfg[k] for k in ("L", "T", "nx", "nt", "alpha"))
    dx = L / (nx - 1)                 # spatial step size
    dt = T / nt                       # temporal step size
    r = alpha * dt / dx ** 2          # CFL number

    if r > 0.5:
        raise ValueError(
            f"Stability condition violated: r={r:.3f}>0.5 "
            "(increase nx or reduce dt)"
        )

    # ----- grid and initial field ------------------------------------------------
    x = np.linspace(0.0, L, nx)
    u = initial_condition(x, cfg)
    apply_boundary(u, cfg)

    # ----- storage ----------------------------------------------------------------
    output_interval = cfg.get("output_interval", 1)
    n_out = nt // output_interval + 1
    u_grid = np.empty((n_out, nx), dtype=float)
    u_grid[0, :] = u.copy()

    # ----- explicit time stepping ------------------------------------------------
    out_idx = 1
    for n in range(1, nt + 1):
        # interior update (FTCS)
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        apply_boundary(u, cfg)

        # store when required
        if n % output_interval == 0:
            u_grid[out_idx, :] = u.copy()
            out_idx += 1

    return u_grid, x


def export_to_csv(u_grid: np.ndarray, x: np.ndarray,
                  cfg: dict, out_path: Path) -> None:
    """
    Write the temperature data to a CSV file.

    The first column contains the simulation time, all subsequent columns are
    the temperature at the corresponding spatial node.

    Parameters
    ----------
    u_grid : numpy.ndarray
        Temperature matrix ``(n_time, nx)``.
    x : numpy.ndarray
        Spatial coordinates.
    cfg : dict
        Configuration (used for the time vector).
    out_path : pathlib.Path
        Destination file (overwrites if it already exists).
    """
    # Build the time vector that matches the stored snapshots.
    dt_out = cfg["T"] / cfg["nt"] * cfg.get("output_interval", 1)
    time_vec = np.arange(0.0, cfg["T"] + dt_out, dt_out)

    df = pd.DataFrame(u_grid, columns=[f"x={xi:.5g}" for xi in x])
    df.insert(0, "time", time_vec)
    df.to_csv(out_path, index=False, float_format="%.6e")


# ----------------------------------------------------------------------
# Command‑line interface
# ----------------------------------------------------------------------
def main() -> None:
    """
    Entry point for the command‑line interface.

    The function parses arguments, runs the solver, writes the CSV file
    and displays the optional Matplotlib plots.
    """
    parser = argparse.ArgumentParser(
        description="1‑D heat‑equation solver (explicit FTCS)."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to JSON configuration file (e.g. config.json).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("result.csv"),
        help="Destination CSV file (default: result.csv).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Run the simulation
    u_grid, x = solve_heat(cfg)

    # Persist results
    export_to_csv(u_grid, x, cfg, args.output)

    # Optional visualisation
    plot_snapshot(u_grid, x, cfg)   # last snapshot
    plot_solution(u_grid, x, cfg)   # full heat‑map

    print(f"Simulation finished – data written to {args.output}")


if __name__ == "__main__":
    main()