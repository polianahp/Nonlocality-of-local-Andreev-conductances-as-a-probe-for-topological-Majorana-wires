import importlib
import math
import numpy as np
import itertools as itr
import multiprocessing as mp
from typing import Any, Dict, List, Tuple
from pathlib import Path
from omegaconf import OmegaConf, DictConfig, ListConfig
from src.config import PathConfigs
import src.barrier_calibration as bc
import src.helpers as hp
import xarray as xr


class ConfigValidationError(ValueError):
    """Raised when resolved simulation configuration fails preflight validation."""


_MISSING = object()


def _is_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _is_num(v: Any) -> bool:
    return (
        not isinstance(v, (bool, np.bool_))
        and isinstance(v, (int, float, np.number))
        and math.isfinite(float(v))
    )


def _get_path(node: Any, path: str) -> Any:
    """Return value at dot-separated path, or _MISSING if absent/missing."""
    cur = node
    for part in path.split("."):
        if not isinstance(cur, (dict, DictConfig)) or part not in cur:
            return _MISSING
        if isinstance(cur, DictConfig) and OmegaConf.is_missing(cur, part):
            return _MISSING
        cur = cur[part]
    return cur


def resolve_gap_threshold_factor(v0: float, cfg_val: Any) -> float:
    """Resolve Stage 2 gap_threshold_factor from disorder amplitude V0."""
    if _is_num(cfg_val):
        val = float(cfg_val)
        if val <= 0.0:
            raise ValueError(f"gap_threshold_factor must be > 0, got {val}")
        return val
    if isinstance(cfg_val, (dict, DictConfig)):
        for key, factor in cfg_val.items():
            if math.isclose(float(key), float(v0), abs_tol=1e-6):
                if not _is_num(factor) or float(factor) <= 0.0:
                    raise ValueError(f"gap_threshold_factor[{key!r}] must be > 0, got {factor!r}")
                return float(factor)
        raise ValueError(
            f"No gap_threshold_factor configured for disorder V0={v0}. Configured keys: {list(cfg_val.keys())}"
        )
    raise TypeError(f"Expected float or mapping for gap_threshold_factor, got {type(cfg_val).__name__}")


# Unified schema rules: (dot_path, rule)
# Rule tokens: "present", "mapping", "bool", "int", "int>=0", "int>=1",
#              "num", "num>=0", "num>0", "str", or tuple of allowed strings.
_BASE_SCHEMA: Tuple[Tuple[str, Any], ...] = (
    ("acceleration_type", ("parallel", "serial")),
    ("num_workers", "present"),
    ("hamiltonian_mode", ("legacy", "exact")),
    ("outputs.dirname", "str"),
    ("calculation_includes.spectra", "bool"),
    ("calculation_includes.localization", "bool"),
    ("calculation_includes.barrier_sweep", "bool"),
    ("calculation_includes.tgp_stage1", "bool"),
    ("calculation_includes.tgp_stage2", "bool"),
    ("calculation_includes.stage2_fullgrid", "bool"),
    ("calculation_includes.pfaffian", "bool"),
    ("calculation_includes.save_old_data_format", "bool"),
    ("simulation.geometry.Ls", "int>=1"),
    ("simulation.geometry.Ln", "int>=0"),
    ("simulation.geometry.Lb", "int>=0"),
    ("simulation.geometry.a0", "num>0"),
    ("simulation.geometry.ms", "num>0"),
    ("simulation.geometry.Delta_0", "num>0"),
    ("simulation.geometry.gamma", "num>=0"),
    ("simulation.geometry.mu_n", "num"),
    ("simulation.disorder.is_real_space", "bool"),
    ("simulation.disorder.disorder_fpath", "str"),
    ("simulation.disorder.V0", "num>=0"),
    ("simulation.disorder.lambda_dis", "present"),
    ("simulation.resolution.mu_min", "num"),
    ("simulation.resolution.mu_max", "num"),
    ("simulation.resolution.mu_dist", "num>0"),
    ("simulation.resolution.Vz_min", "num"),
    ("simulation.resolution.Vz_max", "num"),
    ("simulation.resolution.Vz_dist", "num>0"),
    ("simulation.resolution.num_engs", "int>=1"),
    ("simulation.resolution.temperatures", "present"),
    ("simulation.barrier_calibration.calibrate_cutters", "bool"),
    ("simulation.barrier_calibration.sweep_gnmin", "num>0"),
    ("simulation.barrier_calibration.sweep_gnmax", "num>0"),
    ("simulation.barrier_calibration.sweep_gnres", "num>0"),
    ("simulation.barrier_calibration.sweep_baseline_mode", ("highest", "three_point")),
    ("simulation.barrier_calibration.mu_min", "num"),
    ("simulation.barrier_calibration.mu_max", "num"),
    ("simulation.barrier_calibration.n_mu_points", "int>=1"),
    ("protocol.tgp", "mapping"),
)

_CALIB_SCHEMA: Tuple[Tuple[str, Any], ...] = (
    ("simulation.barrier_calibration.energy", "num>0"),
    ("simulation.barrier_calibration.u_min", "num"),
    ("simulation.barrier_calibration.u_max", "num"),
    ("simulation.barrier_calibration.pinch_off_tol", "num>0"),
    ("simulation.barrier_calibration.peak_search_start_u", "num"),
    ("simulation.barrier_calibration.peak_search_step", "num>0"),
    ("simulation.barrier_calibration.tol", "num>0"),
    ("simulation.barrier_calibration.max_iter", "int>=1"),
)

_STAGE1_SCHEMA: Tuple[Tuple[str, Any], ...] = (
    ("protocol.tgp.stage1.pairing_seed", "int"),
    ("protocol.tgp.stage1.quadrature_method", ("legendre", "double_exponential")),
    ("protocol.tgp.stage1.quadrature_nodes", "int>=1"),
)

_STAGE2_SCHEMA: Tuple[Tuple[str, Any], ...] = (
    ("simulation.barrier_calibration.stage2_target_Gns", "present"),
    ("simulation.barrier_calibration.stage2_gn_min", "num>0"),
    ("simulation.barrier_calibration.stage2_min_gn_spacing", "num>0"),
    ("protocol.tgp.stage2.median_size", "present"),
    ("protocol.tgp.stage2.gauss_sigma", "present"),
    ("protocol.tgp.stage2.gap_threshold_factor", "present"),
    ("protocol.tgp.stage2.noise_threshold", "num>=0"),
    ("protocol.tgp.stage2.upper_conductance_threshold", "present"),
)


def _validate_rules(config: Any, rules: Tuple[Tuple[str, Any], ...], errors: List[str]) -> Dict[str, Any]:
    """Check key presence and scalar type/range rules; return resolved values."""
    vals: Dict[str, Any] = {}
    for path, rule in rules:
        val = _get_path(config, path)
        if val is _MISSING:
            errors.append(f"Missing required key: {path}")
            continue
        vals[path] = val

        if rule == "present":
            continue
        if rule == "mapping" and not isinstance(val, (dict, DictConfig)):
            errors.append(f"{path} must be a mapping, got {type(val).__name__}")
        elif rule == "bool" and not isinstance(val, (bool, np.bool_)):
            errors.append(f"{path} must be a bool, got {val!r}")
        elif rule == "str" and (not isinstance(val, str) or val.strip() == ""):
            errors.append(f"{path} must be a non-empty string, got {val!r}")
        elif isinstance(rule, tuple) and (not isinstance(val, str) or val not in rule):
            errors.append(f"{path} must be one of {rule}, got {val!r}")
        elif rule in ("int", "int>=0", "int>=1"):
            if not _is_int(val):
                errors.append(f"{path} must be an int, got {val!r}")
            elif (rule == "int>=0" and int(val) < 0) or (rule == "int>=1" and int(val) < 1):
                errors.append(f"{path} out of range ({rule}), got {val!r}")
        elif rule in ("num", "num>=0", "num>0"):
            if not _is_num(val):
                errors.append(f"{path} must be a finite number, got {val!r}")
            elif (rule == "num>=0" and float(val) < 0.0) or (rule == "num>0" and float(val) <= 0.0):
                errors.append(f"{path} out of range ({rule}), got {val!r}")
    return vals





def _load_and_merge_defaults(node: Any, defaults_dir: Path) -> Any:
    """
    Recursively resolves defaults bottom-up so that sub-section defaults override
    the defaults of the layer above, and parameters explicitly specified in the
    main yaml config override all defaults.
    """
    if not isinstance(node, (dict, DictConfig)):
        return node

    for key in list(node.keys()):
        if key != "default":
            node[key] = _load_and_merge_defaults(node[key], defaults_dir)

    if "default" in node and node["default"]:
        default_file = defaults_dir / str(node["default"])
        if not default_file.exists():
            raise FileNotFoundError(f"Default config '{node['default']}' not found at: {default_file}")

        default_cfg = OmegaConf.load(default_file)
        default_cfg = _load_and_merge_defaults(default_cfg, defaults_dir)
        node = OmegaConf.merge(default_cfg, node)

    return node


def _resolve_baseline_gns(target_gns: np.ndarray, calib_cfg: Any) -> np.ndarray:
    """Resolve stationary baseline conductances for barrier sweeps from calibrated targets."""
    if len(target_gns) == 0:
        raise ValueError("Cannot resolve sweep baselines from empty target_gns.")
    mode = str(calib_cfg["sweep_baseline_mode"])
    if mode == "highest":
        return np.array([float(target_gns[-1])], dtype=float)
    if mode == "three_point":
        mid_idx = len(target_gns) // 2
        return np.array(
            [float(target_gns[0]), float(target_gns[mid_idx]), float(target_gns[-1])],
            dtype=float,
        )
    raise ValueError(
        f"Unsupported sweep_baseline_mode={mode!r}; expected 'highest' or 'three_point'."
    )


class ConfigManager:
    """
    Recursively loads yaml file and its defaults.
    """

    @staticmethod
    def validate(config: Any) -> None:
        """
        Fail-loudly preflight validation of the resolved simulation configuration.
        Checks required keys, types, and cross-field constraints before calibration or compute.
        """
        if not isinstance(config, (dict, DictConfig)):
            raise ConfigValidationError(
                f"Root configuration must be a mapping, got {type(config).__name__}"
            )

        errors: List[str] = []

        constants_file = PathConfigs.PARAMETERS / "Defaults" / "physical_constants.yaml"
        if not constants_file.exists():
            errors.append(f"Canonical physical constants file not found: {constants_file}")
        else:
            _validate_rules(
                OmegaConf.load(constants_file),
                tuple((k, "num>0") for k in ("hbar", "m0", "e0", "k_B")),
                errors,
            )

        vals = _validate_rules(config, _BASE_SCHEMA, errors)

        # Worker configuration
        if "num_workers" in vals:
            nw = vals["num_workers"]
            valid_str = isinstance(nw, str) and nw.lower() == "max"
            valid_int = _is_int(nw) and int(nw) != 0
            if not (valid_str or valid_int):
                errors.append(f"num_workers must be 'max' or a non-zero int, got {nw!r}")
            elif vals.get("acceleration_type") == "parallel":
                resolved_nw = hp.get_workers(nw if valid_str else int(nw))
                if not isinstance(resolved_nw, int) or resolved_nw < 1:
                    errors.append(f"Resolved worker count hp.get_workers({nw!r})={resolved_nw!r} must be >= 1")

        # Disorder file & lambda_dis
        dfp = vals.get("simulation.disorder.disorder_fpath")
        if isinstance(dfp, str) and dfp.strip() and not (PathConfigs.RUN_FILES / dfp).exists():
            errors.append(f"simulation.disorder.disorder_fpath not found at: {PathConfigs.RUN_FILES / dfp}")
        if "simulation.disorder.is_real_space" in vals and "simulation.disorder.lambda_dis" in vals:
            is_rs = vals["simulation.disorder.is_real_space"]
            lam = vals["simulation.disorder.lambda_dis"]
            if is_rs is True and lam is not None and (not _is_num(lam) or float(lam) <= 0.0):
                errors.append(f"simulation.disorder.lambda_dis must be null or > 0 when is_real_space=True, got {lam!r}")
            elif is_rs is False and (lam is None or not _is_num(lam) or float(lam) <= 0.0):
                errors.append(f"simulation.disorder.lambda_dis must be > 0 when is_real_space=False, got {lam!r}")

        # Resolution ranges & temperatures
        for axis in ("mu", "Vz"):
            lo, hi, step = (
                vals.get(f"simulation.resolution.{axis}_min"),
                vals.get(f"simulation.resolution.{axis}_max"),
                vals.get(f"simulation.resolution.{axis}_dist"),
            )
            if _is_num(lo) and _is_num(hi) and _is_num(step) and float(step) > 0:
                if float(hi) <= float(lo) or int(np.round((float(hi) - float(lo)) / float(step))) < 1:
                    errors.append(f"simulation.resolution must yield >= 1 {axis} point (min={lo}, max={hi}, dist={step})")

        if "simulation.resolution.temperatures" in vals:
            temps = vals["simulation.resolution.temperatures"]
            if not isinstance(temps, (list, tuple, ListConfig)) or len(temps) == 0 or not all(
                _is_num(t) and float(t) >= 0.0 for t in temps
            ):
                errors.append(f"simulation.resolution.temperatures must be a non-empty list of finite numbers >= 0, got {temps!r}")

        # Baseline sweep & calibration bounds
        gn_min, gn_max = vals.get("simulation.barrier_calibration.sweep_gnmin"), vals.get("simulation.barrier_calibration.sweep_gnmax")
        if _is_num(gn_min) and _is_num(gn_max) and float(gn_max) < float(gn_min):
            errors.append(f"simulation.barrier_calibration.sweep_gnmax ({gn_max}) must be >= sweep_gnmin ({gn_min})")
        c_mu_min, c_mu_max = vals.get("simulation.barrier_calibration.mu_min"), vals.get("simulation.barrier_calibration.mu_max")
        if _is_num(c_mu_min) and _is_num(c_mu_max) and float(c_mu_max) < float(c_mu_min):
            errors.append(f"simulation.barrier_calibration.mu_max ({c_mu_max}) must be >= mu_min ({c_mu_min})")

        # Conditional sections driven by calculation_includes
        incl_spectra = vals.get("calculation_includes.spectra") is True
        incl_loc = vals.get("calculation_includes.localization") is True
        incl_sweep = vals.get("calculation_includes.barrier_sweep") is True
        incl_s1 = vals.get("calculation_includes.tgp_stage1") is True
        incl_s2 = vals.get("calculation_includes.tgp_stage2") is True
        cal_cutters = vals.get("simulation.barrier_calibration.calibrate_cutters") is True

        cond_rules: List[Tuple[str, Any]] = []
        if incl_spectra:
            cond_rules.append(("simulation.resolution.num_eigenvalues", "int>=1"))
            if incl_loc:
                cond_rules.append(("simulation.resolution.weight_threshold", "num>=0"))
        if incl_sweep:
            cond_rules.append(("simulation.resolution.barrier_quadrature_nodes", "int>=1"))
            if not (cal_cutters or incl_s1):
                errors.append(
                    "calculation_includes.barrier_sweep=True requires simulation.barrier_calibration.calibrate_cutters=True or calculation_includes.tgp_stage1=True so stage1_cutters are calibrated"
                )
        if cal_cutters or incl_s1 or incl_s2:
            cond_rules.extend(_CALIB_SCHEMA)
        if incl_s1:
            cond_rules.extend(_STAGE1_SCHEMA)
        if incl_s2:
            cond_rules.extend(_STAGE2_SCHEMA)

        cvals = _validate_rules(config, tuple(cond_rules), errors)

        # Calibration range checks
        if "simulation.barrier_calibration.energy" in cvals and _is_num(vals.get("simulation.geometry.Delta_0")):
            if float(cvals["simulation.barrier_calibration.energy"]) <= float(vals["simulation.geometry.Delta_0"]):
                errors.append("simulation.barrier_calibration.energy must be > simulation.geometry.Delta_0")
        u_min, u_max = cvals.get("simulation.barrier_calibration.u_min"), cvals.get("simulation.barrier_calibration.u_max")
        if _is_num(u_min) and _is_num(u_max):
            if float(u_min) >= float(u_max):
                errors.append(f"simulation.barrier_calibration.u_min ({u_min}) must be < u_max ({u_max})")
            start_u = cvals.get("simulation.barrier_calibration.peak_search_start_u")
            if _is_num(start_u) and not (float(u_min) <= float(start_u) <= float(u_max)):
                errors.append(f"simulation.barrier_calibration.peak_search_start_u ({start_u}) must lie in [{u_min}, {u_max}]")

        # Stage 2 specifics (only cross-checks not covered by scalar table)
        if incl_s2:
            if vals.get("calculation_includes.stage2_fullgrid") is True:
                if vals.get("calculation_includes.pfaffian") is False:
                    errors.append("calculation_includes.tgp_stage2=True with stage2_fullgrid=True requires calculation_includes.pfaffian=True")
                try:
                    importlib.import_module("tgp.two")
                except Exception as exc:
                    errors.append(f"tgp.two could not be imported: {type(exc).__name__}: {exc}")

            s2_gns = cvals.get("simulation.barrier_calibration.stage2_target_Gns")
            if "simulation.barrier_calibration.stage2_target_Gns" in cvals:
                if not isinstance(s2_gns, (list, tuple, ListConfig)) or len(s2_gns) < 2 or not all(_is_num(g) and float(g) > 0.0 for g in s2_gns):
                    errors.append(f"simulation.barrier_calibration.stage2_target_Gns must be >= 2 positive numbers, got {s2_gns!r}")

            raw_u = cvals.get("protocol.tgp.stage2.upper_conductance_threshold")
            if "protocol.tgp.stage2.upper_conductance_threshold" in cvals and raw_u is not None:
                if not _is_num(raw_u) or float(raw_u) <= 0.0:
                    errors.append(f"protocol.tgp.stage2.upper_conductance_threshold must be null or > 0, got {raw_u!r}")

            raw_m = cvals.get("protocol.tgp.stage2.median_size")
            if "protocol.tgp.stage2.median_size" in cvals:
                ok_m = (_is_int(raw_m) and int(raw_m) >= 1) or (
                    isinstance(raw_m, (list, tuple, ListConfig)) and len(raw_m) == 2 and all(_is_int(x) and int(x) >= 1 for x in raw_m)
                )
                if not ok_m:
                    errors.append(f"protocol.tgp.stage2.median_size must be int >= 1 or 2-element int sequence, got {raw_m!r}")

            raw_s = cvals.get("protocol.tgp.stage2.gauss_sigma")
            if "protocol.tgp.stage2.gauss_sigma" in cvals:
                ok_s = (_is_num(raw_s) and float(raw_s) >= 0.0) or (
                    isinstance(raw_s, (list, tuple, ListConfig)) and len(raw_s) == 2 and all(_is_num(x) and float(x) >= 0.0 for x in raw_s)
                )
                if not ok_s:
                    errors.append(f"protocol.tgp.stage2.gauss_sigma must be >= 0 or 2-element sequence >= 0, got {raw_s!r}")

            if "protocol.tgp.stage2.gap_threshold_factor" in cvals and _is_num(vals.get("simulation.disorder.V0")):
                try:
                    resolve_gap_threshold_factor(float(vals["simulation.disorder.V0"]), cvals["protocol.tgp.stage2.gap_threshold_factor"])
                except (ValueError, TypeError) as exc:
                    errors.append(f"protocol.tgp.stage2.gap_threshold_factor invalid: {exc}")

        if errors:
            raise ConfigValidationError(
                f"Configuration validation failed with {len(errors)} error(s):\n  - "
                + "\n  - ".join(errors)
            )

    @staticmethod
    def initialize(config_file: str, cli_args=None, validate: bool = True) -> DictConfig:
        config_path = Path(PathConfigs.PARAMETERS / config_file)
        if not config_path.exists():
            alt_path = Path(config_file)
            if alt_path.exists():
                config_path = alt_path
            else:
                for base in [PathConfigs.ROOT, PathConfigs.ROOT / "Inputs", PathConfigs.PARAMETERS]:
                    candidate = base / config_file
                    if candidate.exists():
                        config_path = candidate
                        break
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")

        config = OmegaConf.load(config_path)
        defaults_dir = Path(PathConfigs.PARAMETERS / "Defaults")
        resolved = _load_and_merge_defaults(config, defaults_dir)
        if validate:
            ConfigManager.validate(resolved)
        return resolved

    @staticmethod
    def log_artifact(config: Any, state: Any, output_dir: Path):
        """
        Dumps the fully resolved configuration to a YAML file in the output directory.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact_file = output_dir / "resolved_params.yaml"
        state_file = output_dir / "state.npz"
        if not isinstance(config, DictConfig):
            conf = OmegaConf.create(config)
        else:
            conf = config
        OmegaConf.save(config=conf, f=artifact_file)
        state_dict = {
            k: v for k, v in state.__dict__.items()
            if isinstance(v, (np.ndarray, list, float, int, str, bool))
        }
        np.savez(state_file, **state_dict)
        print(f"Params Artifact logged to: {artifact_file}")
        print(f"Derived State Artifact logged to: {state_file}")


class SimulationState:
    """
    Holds the derived physical parameters and coordinate arrays.
    Initialized from an OmegaConf DictConfig.
    """
    def __init__(self, config: Any):
        constants_file = PathConfigs.PARAMETERS / "Defaults" / "physical_constants.yaml"
        if not constants_file.exists():
            raise FileNotFoundError(f"Canonical physical constants file not found: {constants_file}")
        constants = OmegaConf.load(constants_file)

        # Free-electron dispersion coefficient eta_m = (hbar^2 / m_0) in eV * Angstrom^2
        eta_m = (constants.hbar**2 * constants.e0 * 1e20) / constants.m0

        geom = config.simulation.geometry
        disorder = config.simulation.disorder
        res = config.simulation.resolution
        calib = config.simulation.barrier_calibration
        calc = config.calculation_includes

        # Derived physical parameters
        a0 = geom.a0
        ms = geom.ms
        Delta_0 = geom.Delta_0
        gamma = geom.gamma
        Ls = geom.Ls
        self.t = 1000 * eta_m / (2 * a0**2 * ms)
        print(f"Derived Hopping Parameter t: {self.t:.4f}")
        self.alpha = 140.0 / a0
        self.Delta = Delta_0 * gamma / (Delta_0 + gamma)

        self.Ln = int(geom.Ln)
        self.Lb = int(geom.Lb)
        self.Ls = int(geom.Ls)
        self.mu_n = float(geom.mu_n)
        self.Delta0 = float(geom.Delta_0)
        self.gamma = float(geom.gamma)
        self.mu_leads = self.t
        self.k_B = float(constants.k_B)

        # Sweep coordinate arrays
        mu_max = res.mu_max
        mu_min = res.mu_min
        mu_dist = res.mu_dist
        Vz_max = res.Vz_max
        Vz_min = res.Vz_min
        Vz_dist = res.Vz_dist

        Nmu = int(np.round((mu_max - mu_min) / mu_dist))
        Nvz = int(np.round((Vz_max - Vz_min) / Vz_dist))

        self.mu_var = np.round(np.asarray([mu_min + n * mu_dist for n in range(Nmu)]), decimals=2)
        self.Vz_var = np.round(np.asarray([Vz_min + n * Vz_dist for n in range(Nvz)]), decimals=2)

        self.params_list = np.asarray([
            [i, p[0], p[1]]
            for i, p in enumerate(itr.product(self.mu_var, self.Vz_var))
        ])

        # Disorder realization (Vdisx is stored in meV, already scaled by V0)
        disorder_path = PathConfigs.RUN_FILES / disorder.disorder_fpath
        lambda_dis = disorder.lambda_dis
        is_real_space = disorder.is_real_space

        self.V0 = float(disorder.V0)
        self.Vdisx = hp.initialize_vdis_from_data(
            disorder_path,
            V0=self.V0,
            lambda_dis=lambda_dis,
            Ls=Ls,
            is_real_space=is_real_space,
        )

        self.energies = np.linspace(-0.5, 0.5, res.num_engs)

        sweep_gnmin = calib.sweep_gnmin
        sweep_gnmax = calib.sweep_gnmax
        sweep_gnres = calib.sweep_gnres
        num = int(np.round((sweep_gnmax - sweep_gnmin) / sweep_gnres)) + 1

        nominal_stage1_gns = np.round(np.linspace(sweep_gnmin, sweep_gnmax, num), decimals=2)

        calib_workers = hp.get_workers(config.num_workers) if config.acceleration_type == "parallel" else 1
        default_mu_pts = np.linspace(float(calib.mu_min), float(calib.mu_max), int(calib.n_mu_points))

        need_calib = bool(calib.calibrate_cutters or calc.tgp_stage1 or calc.tgp_stage2)
        need_calib_pool = calib_workers > 1 and need_calib
        pool = mp.Pool(processes=int(calib_workers)) if need_calib_pool else None

        self.stage1_cutters = None
        self.target_GNs = nominal_stage1_gns
        self.baseline_GNs = _resolve_baseline_gns(self.target_GNs, calib)
        self.tgp_stage1_pairs = None
        self.stage2_cutters = None

        try:
            if need_calib:
                print("--- Running Pre-Health Check at Pinch-Off Limit ---")
                g_pinch_l, g_pinch_r = bc.check_wire_health(
                    calibration_cfg=calib,
                    geometry_cfg=geom,
                    Vdisx=self.Vdisx,
                    t=self.t,
                    alpha=self.alpha,
                    mu_leads=self.mu_leads,
                    mu_points=default_mu_pts,
                    pool=pool,
                )
                print(f"Pre-health check passed: G_left={g_pinch_l:.3e}, G_right={g_pinch_r:.3e}")

            # Stage 1 / Barrier Sweep calibration (shared 61-pt mu median)
            if calib.calibrate_cutters or calc.tgp_stage1:
                print(f"--- Running Stage 1 Cutter Calibration (nominal={len(nominal_stage1_gns)} pts) ---")
                self.stage1_cutters = bc.calibrate_stage1_wire_cutters(
                    nominal_targets=nominal_stage1_gns,
                    calibration_cfg=calib,
                    geometry_cfg=geom,
                    Vdisx=self.Vdisx,
                    t=self.t,
                    alpha=self.alpha,
                    mu_leads=self.mu_leads,
                    mu_points=default_mu_pts,
                    pool=pool,
                )
                self.target_GNs = self.stage1_cutters.coords["G_n"].values
                self.baseline_GNs = _resolve_baseline_gns(self.target_GNs, calib)
                print(f"Calibrated Stage 1 Cutters [G_n, barrier_side]:\n{self.stage1_cutters}")

            if calc.tgp_stage1:
                tgp1 = config.protocol.tgp.stage1
                seed = int(tgp1.pairing_seed)
                actual_gns = self.stage1_cutters.coords["G_n"].values
                n_c1 = len(actual_gns)
                rng = np.random.default_rng(seed)
                left_idx = np.arange(n_c1)
                right_idx = rng.permutation(n_c1)

                self.tgp_stage1_pairs = xr.Dataset(
                    coords={
                        "cutter_pair_index": np.arange(n_c1, dtype=int),
                        "G_n_left": ("cutter_pair_index", actual_gns[left_idx]),
                        "G_n_right": ("cutter_pair_index", actual_gns[right_idx]),
                        "V_leftcutter": ("cutter_pair_index", self.stage1_cutters.sel(barrier_side="left").values[left_idx]),
                        "V_rightcutter": ("cutter_pair_index", self.stage1_cutters.sel(barrier_side="right").values[right_idx]),
                    }
                )

            if calc.tgp_stage2:
                unique_mus = np.unique(self.mu_var)
                print(f"--- Calibrating TGP Stage 2 Cutters across {len(unique_mus)} mu rows (workers={calib_workers}) ---")
                self.stage2_cutters = bc.calibrate_stage2_wire_cutters(
                    calibration_cfg=calib,
                    geometry_cfg=geom,
                    Vdisx=self.Vdisx,
                    t=self.t,
                    alpha=self.alpha,
                    mu_leads=self.mu_leads,
                    mu_points=unique_mus,
                    pool=pool,
                )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
