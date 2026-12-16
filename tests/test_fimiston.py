"""
Unit tests for Fimiston 3D geological + gold grade modeling modules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.fimiston_loader import desurvey_fimiston_and_composite, load_fimiston_data
from src.data.labels import build_domain_masks, encode_labels
from src.data.loader import TopographySurface, add_depth_features, build_collar_table
from src.models.grade_net import (
    GeoGradeResAttnNet,
    au_to_log10,
    build_grade_knn_context,
    log10_to_au,
)


def test_fimiston_loader_and_cumulative_desurveying():
    data_dir = PROJECT_ROOT / "data"
    df, area_label = load_fimiston_data(data_dir)
    assert "Fimiston" in area_label
    assert len(df) == 3651
    assert set(df["SIMPLE_STRAT"].unique()) == {"cover", "basement"}

    collars = build_collar_table(df)
    assert len(collars) == 42

    topo = TopographySurface(collars)
    comp = add_depth_features(desurvey_fimiston_and_composite(df, step_m=2.0), topo)
    assert len(comp) > 3651
    assert (comp["Au_mean_ppm"] >= 0.0).all()

    # Daughter hole GGGD053B kicks off near GGGD053 at 748.1 m rather than jumping from collar
    g53 = comp[comp["Hole_ID"] == "GGGD053"]
    g53b = comp[comp["Hole_ID"] == "GGGD053B"]
    p53_748 = g53.iloc[(g53["Depth_m"] - 748.1).abs().argsort().iloc[0]]
    p53b_top = g53b.sort_values("Depth_m").iloc[0]
    dist_kickoff = np.hypot(p53_748["X"] - p53b_top["X"], p53_748["Y"] - p53b_top["Y"])
    assert dist_kickoff < 15.0

    comp, _, class_names = encode_labels(comp, min_holes_per_class=1)
    assert len(class_names) == 7
    cover_mask, base_mask = build_domain_masks(comp, class_names)
    reg_idx = class_names.index("Regolith")
    assert cover_mask[reg_idx] == 1.0 and base_mask[reg_idx] == 0.0


def test_grade_net_and_log_transforms():
    au = np.array([0.005, 0.5, 2.5, 10.0], dtype=np.float32)
    recovered = log10_to_au(au_to_log10(au))
    assert np.allclose(au, recovered, atol=1e-4)

    xyz_n = np.random.randn(24, 3).astype(np.float32)
    y_lith = np.random.randint(0, 4, size=24)
    y_au = np.random.uniform(0.01, 3.0, size=24).astype(np.float32)
    holes = np.array([f"H{i // 4}" for i in range(24)])

    tok, idw = build_grade_knn_context(
        xyz_n, xyz_n, y_lith, y_au, k=6, num_lith_classes=4, aniso_z=2.0,
        query_holes=holes, ref_holes=holes, exclude_same_hole=True,
    )
    assert tok.shape == (24, 6, 6 + 4 + 2)
    assert idw.shape == (24,)

    net = GeoGradeResAttnNet(coord_dim=4, token_dim=tok.shape[-1], d_model=32, n_heads=2, rff_dim=8)
    coords = torch.randn(6, 4)
    p_log, p_ore = net(coords, torch.tensor(tok[:6]), torch.tensor(idw[:6]))
    assert p_log.shape == (6,)
    assert p_ore.shape == (6,)


def test_fimiston_config_exists():
    cfg = load_config(str(PROJECT_ROOT / "configs" / "fimiston_config.yaml"))
    assert cfg["study_mode"] == "FIMISTON"
    assert cfg["data"]["sheet_name"] == "MasterSheet"


def test_fimiston_modelling_workbook_and_config():
    cfg = load_config(str(PROJECT_ROOT / "configs" / "fimiston_modelling_config.yaml"))
    assert cfg["study_mode"] == "FIMISTON"
    assert cfg["data"]["excel_filename"] == "Fimiston_mastersheet_for_modelling.xlsx"

    df, area_label = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=cfg["data"]["excel_filename"],
        sheet_name=cfg["data"]["sheet_name"],
        group_lithologies=cfg["data"]["group_lithologies"],
    )
    assert "Fimiston" in area_label
    assert len(df) == 3651
    assert df["Hole_ID"].nunique() == 42
    # All 19 raw lithologies should map cleanly to the 7 grouped units (no "Other")
    assert "Other" not in set(df["Rock type"].unique())
    assert df["Rock type"].nunique() == 7
    assert df["Alteration"].nunique() == 5
    assert (df["Au_mean_ppm"] >= 0.0).all()
    assert (df["Interval_Length_m"] > 0.0).all()


def test_fimiston_host_lithologies_veins_and_geo_grade_context():
    cfg = load_config(str(PROJECT_ROOT / "configs" / "fimiston_modelling_config.yaml"))
    data_cfg = cfg["data"]
    assert cfg["training"]["ore_cutoff_ppm"] == 2.0

    df, _ = load_fimiston_data(
        PROJECT_ROOT / "data",
        filename=data_cfg["excel_filename"],
        sheet_name=data_cfg["sheet_name"],
        group_lithologies=True,
        remove_shear_from_lithology=True,
        separate_felsic_volcano_sed=True,
    )
    rocks = set(df["Rock type"].unique())
    assert "Shear / Vein Zone" not in rocks
    assert "Felsic volcanic rock" in rocks
    assert "Volcano-sedimentary rock" in rocks
    assert "Andesite" in rocks
    assert len(rocks) == 8

    comp = desurvey_fimiston_and_composite(df, step_m=2.0)
    assert "Vein_occurrence" in comp.columns
    assert "Vein_type" in comp.columns
    assert set(comp["Vein_type"].unique()) == {0, 1, 2, 3}

    xyz_n = np.random.randn(20, 3).astype(np.float32)
    y_lith = np.random.randint(0, 8, size=20)
    y_au = np.random.uniform(0.01, 4.0, size=20).astype(np.float32)
    y_alt = np.random.randint(0, 5, size=20)
    y_vt = np.random.randint(0, 4, size=20)
    sh = np.random.uniform(0.0, 3.0, size=20).astype(np.float32)
    tok, idw = build_grade_knn_context(
        xyz_n, xyz_n, y_lith, y_au, k=6, num_lith_classes=8, aniso_z=2.5,
        ore_cutoff_ppm=2.0, ref_alt=y_alt, ref_vein_type=y_vt, ref_shear=sh,
    )
    assert tok.shape == (20, 6, 6 + 8 + 12)
    assert idw.shape == (20,)
