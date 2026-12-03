"""
Configuration management — loads YAML config and merges with CLI overrides.

this is the control pannel of the entire project 
our control pannel controlls the how a 3d geological model been built on geological bore hole data
this contains the information about how the pipeline been run 


##################################### instead of hard coding  all over the code base ################
they are centralized in one place and this file provide 3 layers of priority 

if they are being hard coded in thecoded in any other file then it can create problem of understanding 
#################################### why this is a bad practice ####################################
1. U cant have a track 
2. we cant single source of truth 
3. we cannot overide from the command line 

==> so good way is to keep it in one config file and load it and use 
# think of this like a settings menu so nothing less nothing more 

"""

import copy
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Default config values (fallback when YAML keys are missing)
# ---------------------------------------------------------------------------
_DEFAULTS: Dict[str, Any] = {
    # dicts can be nested they have merging behavior 
    "seed": 42,
    "study_mode": "MT_SEARS",
    "device": "auto",
    "data": {
        "excel_filename": "Mastersheet_Paterson_geology_azimuth_filled.xlsx",
        "sheet_name": "Common_Only",
        "composite_step_m": 5.0,
        "min_holes_per_class": 5,
    },
    "spatial": {
        # how many neigbhors to consider 
        "k_neighbors": 32,
        "aniso_z_scale": 8.0,
    },
    "model": {
        "rff_dim": 64,
        "rff_scale": 2.0,
        "d_model": 128,
        "n_heads": 4,
        "caps_dim": 16,
        "routing_iters": 3,
        "dropout": 0.15,
    },
    "training": {
        "batch_size": 128,
        "epochs_strat": 35,
        "epochs_geo_model": 45,
        "epochs_finetune": 8,
        "lr": 1.5e-3,
        "weight_decay": 1e-4,
        "grad_clip": 2.0,
        "n_folds": 5,
    },
    "grid": {
        "core_quantile_low": 0.02,
        "core_quantile_high": 0.98,
        "depth_quantile_floor": 0.95,
        "max_support_dist_m": 850.0,
        "grid_dims": [80, 80, 50],
        "upsample_factor": 2,
    },
    "postprocessing": {
        "mc_dropout_passes": 16,
        "smooth_sigma": [1.1, 1.1, 0.8],
        "min_component_voxels": 8,
        "slice_borehole_band_m": 300.0,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = base.copy()
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: Optional[str] = None, overrides: Optional[dict] = None) -> dict:
    """
    Load configuration from a YAML file (optional) and merge with defaults.

    Parameters
    ----------
    config_path : str or None
        Path to a YAML config file.  When *None*, use built-in defaults.
    overrides : dict or None
        Additional overrides applied on top of the loaded config.

    Returns
    -------
    dict
        Fully merged configuration dictionary.
    """
    cfg = copy.deepcopy(_DEFAULTS)

    if config_path is not None:
        p = Path(config_path)
        if p.exists():
            with open(p, "r") as f:
                file_cfg = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, file_cfg)

    if overrides:
        cfg = _deep_merge(cfg, overrides)

    return cfg
