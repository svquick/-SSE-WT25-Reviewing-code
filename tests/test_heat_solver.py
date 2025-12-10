# -*- coding: utf-8 -*-
"""
pytest unit‑tests for heat_solver.py
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# the solver is a plain Python module – import it from the project root
from heat_solver import (
    load_config,
    initial_condition,
    apply_boundary,
    solve_heat,
    export_to_csv,
)


# ----------------------------------------------------------------------
# Helper – a very small valid configuration used by several tests
# ----------------------------------------------------------------------
VALID_CFG = {
    "L": 1.0,
    "T": 0.1,
    "nx": 11,
    "nt": 100,
    "alpha": 1e-4,
    "bc_left": 0.0,
    "bc_right": 0.0,
    "initial": 0.0,          # constant zero field
    "output_interval": 10,
}


def write_temp_json(data: dict) -> Path:
    """Write *data* to a temporary JSON file and return the path."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
    with open(tmp.name, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return Path(tmp.name)


# ----------------------------------------------------------------------
# 1. load_config
# ----------------------------------------------------------------------
def test_load_config(tmp_path: Path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(VALID_CFG), encoding="utf-8")

    cfg = load_config(cfg_path)
    # numeric conversion checks
    assert isinstance(cfg["L"], float)
    assert isinstance(cfg["nx"], int)
    # required keys must be present
    for key in ["L", "T", "nx", "nt", "alpha", "bc_left", "bc_right", "initial"]:
        assert key in cfg


def test_load_config_missing_key():
    incomplete = VALID_CFG.copy()
    incomplete.pop("alpha")
    cfg_path = write_temp_json(incomplete)

    with pytest.raises(KeyError) as exc:
        load_config(cfg_path)
    assert "alpha" in str(exc.value)
    os.remove(cfg_path)


# ----------------------------------------------------------------------
# 2. initial_condition
# ----------------------------------------------------------------------
def test_initial_condition_constant():
    x = np.linspace(0, 1, 5)
    cfg = {"initial": 3.5, "L": 1.0}
    u = initial_condition(x, cfg)
    assert np.allclose(u, 3.5)


def test_initial_condition_linear():
    x = np.linspace(0, 1, 5)
    cfg = {"initial": [0.0, 2.0], "L": 1.0}
    u = initial_condition(x, cfg)
    # at x=1 we expect value 2.0, at x=0 value 0.0
    assert np.isclose(u[0], 0.0)
    assert np.isclose(u[-1], 2.0)
    # interior points should be linear
    assert np.allclose(u, 2.0 * x)


def test_initial_condition_sine():
    x = np.linspace(0, 1, 5)
    cfg = {"initial": "sin", "initial_amp": 2.0, "L": 1.0}
    u = initial_condition(x, cfg)
    expected = 2.0 * np.sin(np.pi * x / 1.0)
    assert np.allclose(u, expected)


# ----------------------------------------------------------------------
# 3. solve_heat – basic sanity checks
# ----------------------------------------------------------------------
def test_solve_heat_constant_zero():
    """Zero initial field with homogeneous Dirichlet BCs must stay zero."""
    cfg = VALID_CFG.copy()
    cfg["initial"] = 0.0
    u_grid, x = solve_heat(cfg)

    # every snapshot should be (near) zero
    assert np.allclose(u_grid, 0.0, atol=1e-12)


def test_solve_heat_linear_decay():
    """Linear profile with zero Dirichlet BCs decays towards zero.
    After many time steps the max value must be smaller than the initial max."""
    cfg = VALID_CFG.copy()
    cfg["initial"] = [1.0, 0.0]   # linear ramp, left = 1, right = 0
    cfg["nt"] = 500
    cfg["output_interval"] = 50
    u_grid, _ = solve_heat(cfg)

    initial_max = np.max(u_grid[0])
    final_max = np.max(u_grid[-1])
    assert final_max < initial_max  # diffusion should reduce the peak


def test_cfl_error():
    """Explicit FTCS is unstable for r > 0.5 – the solver must raise."""
    cfg = VALID_CFG.copy()
    cfg["alpha"] = 10.0          # huge diffusivity → r > 0.5
    with pytest.raises(ValueError) as exc:
        solve_heat(cfg)
    assert "Stability condition violated" in str(exc.value)


# ----------------------------------------------------------------------
# 4. export_to_csv
# ----------------------------------------------------------------------
def test_export_to_csv(tmp_path: Path):
    cfg = VALID_CFG.copy()
    cfg["output_interval"] = 20
    u_grid, x = solve_heat(cfg)

    csv_path = tmp_path / "out.csv"
    export_to_csv(u_grid, x, cfg, csv_path)

    # read back with pandas and compare shapes/contents
    df = pd.read_csv(csv_path)
    # first column must be "time"
    assert df.columns[0] == "time"
    # number of rows = number of saved snapshots
    expected_rows = cfg["nt"] // cfg["output_interval"] + 1
    assert len(df) == expected_rows
    # number of spatial columns = nx
    assert len(df.columns) - 1 == cfg["nx"]
    # the first row corresponds to time = 0 and should match the initial condition
    np.testing.assert_allclose(df.iloc[0, 1:].values, u_grid[0])