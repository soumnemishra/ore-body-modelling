"""
Unit tests for Paterson Province 3D Geological Modeling modules.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.loader import (
    build_collar_table,
    TopographySurface,
    desurvey_and_composite,
    add_depth_features,
)
from src.data.labels import encode_labels, build_domain_masks, make_colormap
from src.data.features import CoordinateEncoder, build_knn_context, make_hole_grouped_folds
from src.models.gating import apply_hierarchical_gate


def _make_synthetic_intervals() -> pd.DataFrame:
    rows = []
    for h_idx in range(12):
        hole = f"H{h_idx:03d}"
        e = 500000.0 + (h_idx % 4) * 200.0
        n = 7450000.0 + (h_idx // 4) * 200.0
        rl = 380.0 + (h_idx % 3) * 2.0
        rows.append((hole, 0.0, 20.0, "cover", "Cainozoic", "Quaternary sediments", -90.0, 0.0, e, n, rl, "Test"))
        rows.append((hole, 20.0, 45.0, "cover", "Permian", "Sandstone", -90.0, 0.0, e, n, rl, "Test"))
        rows.append((hole, 45.0, 90.0, "basement", "Rudall", "Schist", -90.0, 0.0, e, n, rl, "Test"))
    return pd.DataFrame(
        rows,
        columns=[
            "Hole_ID", "From", "To", "SIMPLE_STRAT", "ASSOCIATION",
            "Rock type", "Dip", "Azimuth", "Easting", "Northing", "RL", "Location",
        ],
    )


def test_load_config_defaults_and_override():
    cfg_default = load_config(str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    assert cfg_default["study_mode"] == "MT_SEARS"
    cfg_over = load_config(
        str(PROJECT_ROOT / "configs" / "default_config.yaml"),
        overrides={"study_mode": "FULL_PROVINCE", "training": {"epochs_strat": 5}},
    )
    assert cfg_over["study_mode"] == "FULL_PROVINCE"
    assert cfg_over["training"]["epochs_strat"] == 5
    # Ensure defaults were not mutated
    assert load_config()["study_mode"] == "MT_SEARS"


def test_desurvey_topo_and_labels():
    df = _make_synthetic_intervals()
    collars = build_collar_table(df)
    assert len(collars) == 12

    topo = TopographySurface(collars)
    comp = desurvey_and_composite(df, step_m=5.0)
    comp = add_depth_features(comp, topo)
    assert (comp["Depth_Below_Surf"] >= 0.0).all()

    comp, le, class_names = encode_labels(comp, min_holes_per_class=3)
    assert set(class_names) == {"Quaternary sediments", "Sandstone", "Schist"}

    cover_mask, base_mask = build_domain_masks(comp, class_names)
    q_idx = class_names.index("Quaternary sediments")
    s_idx = class_names.index("Schist")
    assert cover_mask[q_idx] == 1.0 and base_mask[q_idx] == 0.0
    assert cover_mask[s_idx] == 0.0 and base_mask[s_idx] == 1.0

    colors, cmap, norm = make_colormap(class_names)
    assert len(colors) == len(class_names)


def test_features_and_exclude_same_hole():
    df = _make_synthetic_intervals()
    collars = build_collar_table(df)
    topo = TopographySurface(collars)
    comp = add_depth_features(desurvey_and_composite(df, step_m=5.0), topo)
    comp, _, class_names = encode_labels(comp, min_holes_per_class=3)

    xyz = comp[["X", "Y", "Z"]].values
    depth = comp["Depth_Below_Surf"].values
    enc = CoordinateEncoder(xyz, depth)
    c4d = enc.encode(xyz, depth)
    assert c4d.shape == (len(comp), 4)

    tokens, tab, idw = build_knn_context(
        c4d[:, :3], c4d[:, :3], comp["y"].values,
        k=8, num_classes=len(class_names), aniso_z=8.0,
        query_holes=comp["Hole_ID"].values,
        ref_holes=comp["Hole_ID"].values,
        exclude_same_hole=True,
    )
    assert tokens.shape == (len(comp), 8, 6 + len(class_names))
    assert np.allclose(idw.sum(axis=1), 1.0, atol=1e-5)

    folds = make_hole_grouped_folds(c4d, comp["y"].values, comp["Hole_ID"].values, n_folds=3)
    assert len(folds) == 3
    for tr, va in folds:
        assert set(comp["Hole_ID"].values[tr]).isdisjoint(set(comp["Hole_ID"].values[va]))


def test_hierarchical_gating_and_capsnet():
    import torch
    from src.models.capsnet import GeoResAttnCapsNetPlus, FocalMarginHybridLoss

    lith = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
    strat = np.array([[0.99, 0.01], [0.01, 0.99]], dtype=np.float32)
    cover_mask = np.array([1.0, 0.0], dtype=np.float32)
    base_mask = np.array([0.0, 1.0], dtype=np.float32)
    gated = apply_hierarchical_gate(lith, strat, cover_mask, base_mask)
    assert gated[0, 0] > 0.98
    assert gated[1, 1] > 0.98

    model = GeoResAttnCapsNetPlus(coord_dim=4, token_dim=9, num_classes=3, d_model=32, n_heads=2, rff_dim=8)
    coords = torch.randn(4, 4)
    tokens = torch.randn(4, 8, 9)
    tokens[..., 5] = 1.0 / 8.0
    out = model(coords, tokens)
    assert out.shape == (4, 3, 16)
    probs = model.predict_probs(coords, tokens)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)

    loss_fn = FocalMarginHybridLoss()
    loss = loss_fn(out, torch.tensor([0, 1, 2, 0]))
    assert torch.isfinite(loss)


def test_postprocessing_and_compliance(tmp_path):
    from src.postprocessing.volume import (
        build_3d_grid,
        compute_masks,
        smooth_and_clean,
        apply_masks,
        compute_entropy,
        extract_unconformity_surface,
        upsample_volume,
        condition_boreholes,
    )
    from src.visualization.compliance import (
        count_isolated_voxels,
        compute_infill_targets,
        generate_compliance_report,
    )

    df = _make_synthetic_intervals()
    collars = build_collar_table(df)
    topo = TopographySurface(collars)
    comp = add_depth_features(desurvey_and_composite(df, step_m=5.0), topo)
    comp, _, class_names = encode_labels(comp, min_holes_per_class=3)
    nc = len(class_names)

    cfg = {
        "grid": {
            "core_quantile_low": 0.0,
            "core_quantile_high": 1.0,
            "depth_quantile_floor": 0.95,
            "grid_dims": [8, 8, 6],
        }
    }
    gx, gy, gz, grid_xyz, dims = build_3d_grid(collars, cfg)
    assert dims == (8, 8, 6)
    assert grid_xyz.shape == (384, 3)

    topo_2d, dist_2d, valid_3d = compute_masks(
        gx, gy, gz, topo, collars[["Easting", "Northing"]].values, max_support_dist=850.0
    )
    assert valid_3d.shape == (8, 8, 6)

    rng = np.random.default_rng(0)
    prob_vol = rng.dirichlet(np.ones(nc), size=(8, 8, 6)).astype(np.float32)
    base_prob = np.linspace(1.0, 0.0, 6)[None, None, :] * np.ones((8, 8, 6))
    entropy = compute_entropy(prob_vol, nc)
    smooth_p, clean_vol = smooth_and_clean(prob_vol, nc, sigma=(0.8, 0.8, 0.5), min_component_voxels=4)
    masked_vol, masked_ent = apply_masks(clean_vol, valid_3d, entropy)
    unconf_z = extract_unconformity_surface(base_prob, gx, gy, gz, topo_2d, dist_2d, 850.0)
    assert unconf_z.shape == (8, 8)

    hi_p, hi_bp, hi_gx, hi_gy, hi_gz, hi_valid, hi_vol = upsample_volume(
        smooth_p, base_prob, topo_2d, dist_2d, gx, gy, gz, factor=2, max_support_dist=850.0
    )
    assert hi_vol.shape == (16, 16, 12)

    hi_cond, before, after = condition_boreholes(hi_vol, comp, hi_gx, hi_gy, hi_gz, gx, gy, gz)
    assert after >= before
    assert after > 90.0

    _ = count_isolated_voxels(masked_vol, nc, min_size=4)
    infill = compute_infill_targets(masked_ent, gx, gy, top_n=5)
    assert len(infill) <= 5

    rep = generate_compliance_report(
        {
            "strat_acc": 95.0, "rule1_violation_pct": 0.0,
            "raw_outliers": 10, "clean_outliers": 0, "min_component_voxels": 4,
            "cv_accuracy": 0.85, "cv_macro_f1": 0.80, "aniso_z_scale": 8.0,
            "air_voxels_masked": 5, "undrilled_masked": 10, "supported_voxels": 369,
            "max_support_dist_m": 850.0, "depth_floor": 90.0,
            "bh_honor_before": before, "bh_honor_after": after, "bh_core_count": len(comp),
            "mc_passes": 4, "mean_entropy": 0.25,
        },
        tmp_path,
    )
    assert len(rep) == 7
    assert (tmp_path / "v3_7rule_compliance_report.csv").exists()


def test_rock_type_column_and_alignment_warning(tmp_path):
    import warnings
    from src.data.loader import load_and_clean, validate_strat_alignment

    df = _make_synthetic_intervals().rename(columns={"Rock type": "ROCK_TYPE"})
    xlsx_path = tmp_path / "grouped_test.xlsx"
    df.to_excel(xlsx_path, sheet_name="Common_Only", index=False)

    loaded, _ = load_and_clean(tmp_path, filename="grouped_test.xlsx", study_mode="FULL_PROVINCE")
    assert "Rock type" in loaded.columns
    assert len(loaded) == len(df)

    # Misaligned cover unit placed in basement should trigger UserWarning
    bad = loaded.copy()
    bad["Rock type"] = "Quaternary soil cover (Officer Basin)"
    bad["SIMPLE_STRAT"] = "basement"
    # Repeat rows so tot >= 20
    bad = pd.concat([bad, bad], ignore_index=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        validate_strat_alignment(bad)
        assert any("Stratigraphic misalignment detected" in str(x.message) for x in w)


def test_validation_suite_helpers():
    from src.training.validation_suite import (
        split_blind_holes,
        run_classical_baselines,
        summarize_benchmarks,
        audit_stratigraphic_columns,
    )

    df = _make_synthetic_intervals()
    collars = build_collar_table(df)
    topo = TopographySurface(collars)
    comp = add_depth_features(desurvey_and_composite(df, step_m=5.0), topo)
    comp, _, class_names = encode_labels(comp, min_holes_per_class=3)

    tr_i, bl_i = split_blind_holes(comp["Hole_ID"].values, test_size=0.25, seed=42)
    assert set(comp["Hole_ID"].values[tr_i]).isdisjoint(set(comp["Hole_ID"].values[bl_i]))

    xyz = comp[["X", "Y", "Z"]].values
    depth = comp["Depth_Below_Surf"].values
    c4d = CoordinateEncoder(xyz, depth).encode(xyz, depth)
    tr_tok, tr_tab, _ = build_knn_context(c4d[tr_i, :3], c4d[tr_i, :3], comp["y"].values[tr_i], 4, len(class_names), 8.0)
    bl_tok, bl_tab, bl_idw = build_knn_context(c4d[bl_i, :3], c4d[tr_i, :3], comp["y"].values[tr_i], 4, len(class_names), 8.0)

    res = run_classical_baselines(c4d[tr_i], tr_tab, comp["y"].values[tr_i], c4d[bl_i], bl_tab, bl_idw, seed=42)
    assert len(res) == 3
    tbl = summarize_benchmarks(comp["y"].values[bl_i], res, class_names)
    assert len(tbl) == 3

    vol = np.zeros((4, 4, 4), dtype=np.int16)
    cover_m = np.array([1.0, 0.0, 0.0])
    base_m = np.array([0.0, 0.0, 1.0])
    audit = audit_stratigraphic_columns(vol, cover_m, base_m, np.full((4, 4), 380.0), np.full((4, 4), 350.0))
    assert audit["strat_inversion_columns"] == 0

