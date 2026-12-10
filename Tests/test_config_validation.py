#!/usr/bin/env python3
"""Preflight validation and fail-loudly configuration tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.config import PathConfigs
from src.parameter_handler import (
    ConfigManager,
    ConfigValidationError,
    resolve_gap_threshold_factor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable


@pytest.fixture
def base_cfg():
    """Clone a valid resolved Stage 2 configuration for isolated mutation tests."""
    return OmegaConf.create(
        OmegaConf.to_container(
            ConfigManager.initialize("Calibrated_Realizations/Multi_Temp/V0_0_872/disorder_realization_0.yaml"),
            resolve=True,
        )
    )


def test_resolve_gap_threshold_factor(base_cfg):
    cfg_val = base_cfg.protocol.tgp.stage2.gap_threshold_factor
    assert resolve_gap_threshold_factor(0.872, cfg_val) == pytest.approx(0.05)
    assert resolve_gap_threshold_factor(0.0, cfg_val) == pytest.approx(0.001)
    assert resolve_gap_threshold_factor(1.2, 0.025) == pytest.approx(0.025)
    with pytest.raises(ValueError, match="No gap_threshold_factor configured"):
        resolve_gap_threshold_factor(0.999, cfg_val)


def test_missing_median_size_and_gauss_sigma_reported_together(base_cfg):
    del base_cfg.protocol.tgp.stage2["median_size"]
    with pytest.raises(ConfigValidationError, match=r"protocol\.tgp\.stage2\.median_size"):
        ConfigManager.validate(base_cfg)

    del base_cfg.protocol.tgp.stage2["gauss_sigma"]
    with pytest.raises(ConfigValidationError) as excinfo:
        ConfigManager.validate(base_cfg)
    msg = str(excinfo.value)
    assert "protocol.tgp.stage2.median_size" in msg
    assert "protocol.tgp.stage2.gauss_sigma" in msg


@pytest.mark.parametrize(
    "mutator, expected_substr",
    [
        (lambda c: setattr(c.protocol.tgp.stage2, "gauss_sigma", [0.0]), "protocol.tgp.stage2.gauss_sigma"),
        (lambda c: setattr(c.protocol.tgp.stage2, "gauss_sigma", [-0.1, 0.0]), "protocol.tgp.stage2.gauss_sigma"),
        (lambda c: setattr(c.protocol.tgp.stage2, "gauss_sigma", "bad"), "protocol.tgp.stage2.gauss_sigma"),
        (lambda c: setattr(c.protocol.tgp.stage2, "median_size", 0), "protocol.tgp.stage2.median_size"),
        (lambda c: setattr(c.protocol.tgp.stage2, "median_size", True), "protocol.tgp.stage2.median_size"),
        (lambda c: setattr(c.protocol.tgp.stage2, "median_size", [2, 2, 2]), "protocol.tgp.stage2.median_size"),
        (lambda c: setattr(c.simulation.disorder, "V0", 0.999), "protocol.tgp.stage2.gap_threshold_factor"),
        (lambda c: setattr(c.protocol.tgp.stage2, "noise_threshold", -1e-5), "protocol.tgp.stage2.noise_threshold"),
        (lambda c: setattr(c.protocol.tgp.stage2, "upper_conductance_threshold", 0.0), "protocol.tgp.stage2.upper_conductance_threshold"),
        (lambda c: setattr(c.calculation_includes, "pfaffian", False), "calculation_includes.pfaffian=True"),
        (lambda c: setattr(c.simulation.disorder, "disorder_fpath", "Nonexistent/missing.npy"), "disorder_fpath not found"),
        (lambda c: setattr(c.simulation.disorder, "lambda_dis", None), "simulation.disorder.lambda_dis"),
        (lambda c: setattr(c.simulation.barrier_calibration, "energy", 0.2), "simulation.barrier_calibration.energy"),
        (lambda c: setattr(c, "acceleration_type", "cuda"), "acceleration_type"),
        (lambda c: setattr(c, "hamiltonian_mode", "bogus"), "hamiltonian_mode"),
        (lambda c: setattr(c.simulation.barrier_calibration, "sweep_baseline_mode", "median"), "sweep_baseline_mode"),
        (lambda c: setattr(c.simulation.resolution, "temperatures", []), "simulation.resolution.temperatures"),
        (lambda c: setattr(c.simulation.resolution, "temperatures", [-5.0]), "simulation.resolution.temperatures"),
        (lambda c: setattr(c.simulation.resolution, "mu_max", c.simulation.resolution.mu_min), "simulation.resolution"),
        (lambda c: setattr(c.simulation.geometry, "Ls", 0), "simulation.geometry.Ls"),
        (lambda c: c.outputs.__delitem__("dirname"), "outputs.dirname"),
    ],
)
def test_validation_rejects_invalid_configs(base_cfg, mutator, expected_substr):
    mutator(base_cfg)
    with pytest.raises(ConfigValidationError) as excinfo:
        ConfigManager.validate(base_cfg)
    assert expected_substr in str(excinfo.value)


def test_barrier_sweep_and_tgp_stage1_cross_constraints(base_cfg):
    # barrier_sweep without calibrate_cutters or tgp_stage1 must fail
    base_cfg.calculation_includes.barrier_sweep = True
    base_cfg.calculation_includes.tgp_stage1 = False
    base_cfg.simulation.barrier_calibration.calibrate_cutters = False
    with pytest.raises(ConfigValidationError, match=r"calculation_includes\.barrier_sweep=True"):
        ConfigManager.validate(base_cfg)

    # Bad quadrature method when tgp_stage1=True must fail
    base_cfg.calculation_includes.tgp_stage1 = True
    base_cfg.protocol.tgp.stage1.quadrature_method = "simpson"
    with pytest.raises(ConfigValidationError, match=r"protocol\.tgp\.stage1\.quadrature_method"):
        ConfigManager.validate(base_cfg)


def test_all_active_production_yamls_pass_validation():
    params_root = PathConfigs.PARAMETERS
    yamls = sorted(
        list((params_root / "Calibrated_Realizations").rglob("*.yaml"))
        + list(params_root.glob("*.yaml"))
        + [params_root / "Archive/test_micro_iteration.yaml"]
    )
    assert len(yamls) > 600, f"Expected > 600 active hierarchical YAMLs, found {len(yamls)}"

    failures = []
    for path in yamls:
        rel = path.relative_to(params_root)
        try:
            ConfigManager.initialize(str(rel))
        except Exception as exc:
            failures.append(f"{rel}: {type(exc).__name__}: {exc}")

    assert not failures, "Validation failed on active YAMLs:\n" + "\n".join(failures[:10])


def test_main_parallel_fails_fast_on_stale_cluster_schema(tmp_path):
    r0_resolved = REPO_ROOT / "Outputs/Data/Multi_Temp/V0_0_872/disorder_realization_0/resolved_params.yaml"
    if r0_resolved.exists():
        resolved_r0 = OmegaConf.to_container(OmegaConf.load(r0_resolved), resolve=False)
        stale_stage2 = dict(resolved_r0["protocol"]["tgp"]["stage2"])
        stale_stage1 = dict(resolved_r0["protocol"]["tgp"]["stage1"])
    else:
        resolved_s2 = OmegaConf.to_container(
            ConfigManager.initialize("Calibrated_Realizations/Multi_Temp/V0_0_872/disorder_realization_0.yaml"),
            resolve=True,
        )
        stale_stage2 = dict(resolved_s2["protocol"]["tgp"]["stage2"])
        stale_stage2.pop("median_size", None)
        stale_stage2.pop("gauss_sigma", None)
        stale_stage1 = dict(resolved_s2["protocol"]["tgp"]["stage1"])

    scratch_dirname = "scratch/test_failfast_config_validation"
    scratch_out_dir = REPO_ROOT / "Outputs/Data" / scratch_dirname
    if scratch_out_dir.exists():
        shutil.rmtree(scratch_out_dir)

    stale_cfg = {
        "acceleration_type": "parallel",
        "num_workers": 2,
        "hamiltonian_mode": "legacy",
        "outputs": {"dirname": scratch_dirname},
        "simulation": {
            "disorder": {
                "is_real_space": False,
                "disorder_fpath": "Fourier_Component_Disorders/fourier_disorder_0.npy",
                "lambda_dis": 4.5,
                "V0": 0.872,
            },
            "geometry": {"default": "geometry/InAs-3micron.yaml"},
            "barrier_calibration": {
                "default": "barrier_calibration/barrier_calibration.yaml",
                "calibrate_cutters": False,
                "sweep_baseline_mode": "highest",
            },
            "resolution": {
                "default": "resolution/resolution_V0_0_872.yaml",
                "temperatures": [40.0],
                "mu_min": 2.40,
                "mu_max": 2.44,
                "mu_dist": 0.02,
                "Vz_min": 0.70,
                "Vz_max": 0.74,
                "Vz_dist": 0.02,
            },
        },
        "calculation_includes": {
            "spectra": False,
            "localization": False,
            "barrier_sweep": False,
            "tgp_stage1": False,
            "tgp_stage2": True,
            "stage2_fullgrid": True,
            "pfaffian": True,
            "save_old_data_format": False,
        },
        "protocol": {
            "default": "protocol/protocol_default.yaml",
            "tgp": {
                "stage1": stale_stage1,
                "stage2": stale_stage2,
            },
        },
    }
    cfg_file = tmp_path / "stale_cluster_cfg.yaml"
    OmegaConf.save(OmegaConf.create(stale_cfg), cfg_file)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [PYTHON_EXE, str(REPO_ROOT / "main_parallel.py"), "--config_file", str(cfg_file), "--workers", "2"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    try:
        assert proc.returncode != 0
        assert elapsed < 5.0, f"Expected fail-fast < 5.0s, took {elapsed:.2f}s"
        assert "ConfigValidationError" in proc.stderr
        assert "protocol.tgp.stage2.median_size" in proc.stderr
        assert "protocol.tgp.stage2.gauss_sigma" in proc.stderr
        assert not scratch_out_dir.exists(), "Fail-fast validation must run before creating output directory"
    finally:
        if scratch_out_dir.exists():
            shutil.rmtree(scratch_out_dir)
