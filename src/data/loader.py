"""
Data loading, cleaning, and topography surface fitting.

Implements Rule 4 (Wellmann & Caumon 2018): No rock predictions above the
real ground surface.  Fits a smooth Thin-Plate-Spline RBF topography surface
from borehole collar RLs.
"""

import math
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator


# ── Study-area location filters ───────────────────────────────────────────
_STUDY_FILTERS = {
    "MT_SEARS": "Idemetsu/Uranerz JV - Mt Sears",
    "RUDALL_REGION": "CRAE - Rudall region",
}

_STUDY_LABELS = {
    "MT_SEARS": "Mt Sears Prospect (Paterson Province)",
    "RUDALL_REGION": "CRAE – Rudall Region",
    "FULL_PROVINCE": "Full Paterson Province",
}


# ══════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════

def _resolve_rock_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise either 'Rock type' or 'ROCK_TYPE' to 'Rock type'."""
    if "Rock type" not in df.columns:
        for alt in ("ROCK_TYPE", "rock_type", "Rock_Type"):
            if alt in df.columns:
                df = df.rename(columns={alt: "Rock type"})
                break
        else:
            raise KeyError(
                f"Expected 'Rock type' or 'ROCK_TYPE' column; found {list(df.columns)}"
            )
    return df


def validate_strat_alignment(df: pd.DataFrame) -> None:
    """
    Warn if rock labels strongly contradict SIMPLE_STRAT (e.g., cover units
    appearing predominantly in basement), which signals column misalignment.
    """
    if len(df) == 0 or "Rock type" not in df.columns or "SIMPLE_STRAT" not in df.columns:
        return
    ct = pd.crosstab(df["Rock type"], df["SIMPLE_STRAT"])
    for rname, row in ct.iterrows():
        cover_cnt = int(row["cover"]) if "cover" in ct.columns else 0
        base_cnt = int(row["basement"]) if "basement" in ct.columns else 0
        tot = cover_cnt + base_cnt
        if tot < 20:
            continue
        low = str(rname).lower()
        if any(k in low for k in ("quaternary", "calcrete", "silcrete")) and base_cnt / tot > 0.25:
            warnings.warn(
                f"Stratigraphic misalignment detected: '{rname}' has "
                f"{base_cnt}/{tot} ({100*base_cnt/tot:.1f}%) rows marked 'basement'. "
                "Verify the rock column is row-aligned with SIMPLE_STRAT.",
                UserWarning,
                stacklevel=2,
            )
        if any(k in low for k in ("rudall", "schist", "gneiss", "granite")) and cover_cnt / tot > 0.25:
            warnings.warn(
                f"Stratigraphic misalignment detected: '{rname}' has "
                f"{cover_cnt}/{tot} ({100*cover_cnt/tot:.1f}%) rows marked 'cover'. "
                "Verify the rock column is row-aligned with SIMPLE_STRAT.",
                UserWarning,
                stacklevel=2,
            )


def build_grouped_rock_type(df: pd.DataFrame) -> pd.Series:
    """
    Construct a cleanly aligned grouped stratigraphic-lithological ROCK_TYPE
    series from aligned (ASSOCIATION, Rock type, LITH_DESC) columns.
    """
    assoc = df["ASSOCIATION"].astype(str).str.strip()
    rock = df["Rock type"].astype(str).str.strip()
    lith = df["LITH_DESC"].astype(str).str.strip()
    lith_low = lith.str.lower()

    out = pd.Series("Others (Officer Basin)", index=df.index, dtype=object)

    out[assoc == "Cainozoic sediments"] = "Quaternary soil cover (Officer Basin)"
    out[assoc == "Permian sediments"] = "Permian sediments (Officer Basin)"
    out[assoc == "Throssell Range Group"] = "Sandstone (Throssell Range Group)"
    out[assoc == "Mesozoic sediments"] = "Mesozoic sediments (Officer Basin)"
    out[assoc == "Cainozoic and Permian sediments"] = "Mixed surficial and Permian sediments (Officer Basin)"
    out[assoc == "Disappointment Group"] = "Mixed sedimentary rocks (Officer Basin)"
    out[assoc == "Fortescue Basin"] = "Others (Officer Basin)"

    # Rudall Complex: Orthogneiss vs Metasediment
    is_rud = assoc == "Rudall Complex"
    is_ortho = is_rud & (
        (lith == "Granitoid gneiss") | lith_low.str.contains("orthogneiss", na=False)
    )
    out[is_rud & ~is_ortho] = "Metasediment (Rudall Complex)"
    out[is_ortho] = "Orthogneiss (Rudall Complex)"

    # Igneous / dykes
    out[assoc.isin(["Neoproterozoic dyke", "Neoproterozoic intrusion", "Fortescue Group"])] = "Dykes (Officer Basin)"
    out[(assoc == "Paterson Province") & (rock == "Granite")] = "Granite (Officer Basin)"
    out[assoc == "Pilbara Craton"] = "Granite (Officer Basin)"
    out[(assoc == "Paterson Province") & (rock == "Dolostone")] = "Sandstone (Yeneena Supergroup)"

    # Lamil Group
    is_lamil = assoc == "Lamil Group"
    out[is_lamil & (rock.isin(["Dolostone"]) | ((rock == "Siltstone") & lith_low.str.contains("well bedded", na=False)))] = "Dolostone (Lamil Group)"
    out[is_lamil & (rock.isin(["Carbonate rocks"]) | ((rock == "Sandstone") & lith_low.str.contains("pyritic quartzite", na=False)))] = "Limestone (Lamil Group)"
    out[is_lamil & (rock == "Sandstone") & ~lith_low.str.contains("pyritic quartzite|quartzite, dark grey shale", na=False)] = "Sandstone (Lamil Group)"
    out[is_lamil & (((rock == "Sandstone") & lith_low.str.contains("quartzite, dark grey shale", na=False)) | ((rock == "Siltstone") & lith_low.str.contains("shale and siltstone", na=False)))] = "Shale (Lamil Group)"
    out[is_lamil & rock.isin(["Metasedimentary rock", "Schist", "Mafic igneous rocks"])] = "Metasediment (Lamil Group)"

    # Remaining regional basins (Tarcunyah, Canning, Officer, Yeneena, Paterson Sandstone)
    out[(assoc == "Tarcunyah Group") & lith_low.str.startswith("carbonates, sandstone")] = "Sandstone (Pindinyah Formation)"
    out[(assoc == "Tarcunyah Group") & ~lith_low.str.startswith("carbonates, sandstone") & rock.isin(["Sandstone", "Shale / mudstone"])] = "Sandstone (Officer Basin)"
    out[assoc.isin(["Officer Basin", "Yeneena Supergroup"]) | ((assoc == "Paterson Province") & (rock == "Sandstone"))] = "Sandstone (Officer Basin)"
    out[((assoc == "Tarcunyah Group") & (rock == "Dolostone")) | (assoc == "Canning Basin")] = "Dolostone (Officer Basin)"

    return out


def load_and_clean(
    data_dir: str | Path,
    filename: str = "Mastersheet_Paterson_geology_azimuth_filled.xlsx",
    sheet_name: str = "Common_Only",
    study_mode: str = "MT_SEARS",
) -> Tuple[pd.DataFrame, str]:
    """
    Load the master Excel sheet and return cleaned interval data.

    Parameters
    ----------
    data_dir : path-like
        Folder containing the Excel file.
    filename, sheet_name : str
        Excel workbook / sheet identifiers.
    study_mode : str
        One of ``MT_SEARS``, ``RUDALL_REGION``, ``FULL_PROVINCE``.

    Returns
    -------
    df : DataFrame
        Cleaned interval data with columns: Hole_ID, From, To,
        SIMPLE_STRAT, ASSOCIATION, Rock type, Dip, Azimuth, Easting,
        Northing, RL, Location.
    area_label : str
        Human-readable study-area name.
    """
    path = Path(data_dir) / filename
    raw = pd.read_excel(path, sheet_name=sheet_name)
    df = _resolve_rock_column(raw.copy())

    # Standardise text columns
    df["SIMPLE_STRAT"] = df["SIMPLE_STRAT"].astype(str).str.strip().str.lower()
    df["Rock type"] = df["Rock type"].astype(str).str.strip()
    df["ASSOCIATION"] = df["ASSOCIATION"].astype(str).str.strip()
    df["Location"] = df["Location"].fillna("Unknown").astype(str).str.strip()

    # Safe numeric defaults and rounding fix from EDA
    df["Dip"] = pd.to_numeric(df["Dip"], errors="coerce").fillna(-90.0)
    df["Azimuth"] = pd.to_numeric(df["Azimuth"], errors="coerce").fillna(0.0)
    if "Depth" in df.columns:
        df["Depth"] = np.maximum(
            pd.to_numeric(df["Depth"], errors="coerce").fillna(df["To"]),
            df["To"],
        )

    # Drop invalid intervals
    df = df[
        (df["To"] > df["From"])
        & df[["Easting", "Northing", "RL"]].notna().all(axis=1)
    ].copy()

    validate_strat_alignment(df)

    # Apply study-area filter
    if study_mode in _STUDY_FILTERS:
        df = df[df["Location"] == _STUDY_FILTERS[study_mode]].copy()

    area_label = _STUDY_LABELS.get(study_mode, "Full Paterson Province")
    return df, area_label


def build_collar_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate interval data to one row per borehole collar.

    Returns DataFrame with columns:
    Hole_ID, Easting, Northing, RL, Max_Depth
    """
    return df.groupby("Hole_ID", as_index=False).agg(
        Easting=("Easting", "first"),
        Northing=("Northing", "first"),
        RL=("RL", "first"),
        Max_Depth=("To", "max"),
    )


# ── Topography Surface Fitting (Rule 4) ──────────────────────────────────

class TopographySurface:
    """
    Thin-Plate-Spline RBF surface fitted from borehole collar RLs.

    Implements Wellmann & Caumon (2018) Rule 4: *No rock in air* —
    every 3-D prediction above this surface is clipped.
    """

    def __init__(self, collars_df: pd.DataFrame, smoothing: float = 1.0):
        xy = collars_df[["Easting", "Northing"]].values
        self._mean = xy.mean(axis=0)
        self._scale = max(xy[:, 0].std(), xy[:, 1].std(), 1.0)
        self._rl_min = collars_df["RL"].min() - 5.0
        self._rl_max = collars_df["RL"].max() + 5.0

        self._rbf = RBFInterpolator(
            (xy - self._mean) / self._scale,
            collars_df["RL"].values,
            kernel="thin_plate_spline",
            smoothing=smoothing,
        )

    def predict(self, xy: np.ndarray) -> np.ndarray:
        """Return ground-surface RL at each (Easting, Northing) pair."""
        xy_norm = (xy - self._mean) / self._scale
        return np.clip(self._rbf(xy_norm), self._rl_min, self._rl_max)

    @property
    def mean_xy(self) -> np.ndarray:
        return self._mean

    @property
    def scale_xy(self) -> float:
        return self._scale


# ── Desurveying & Compositing ─────────────────────────────────────────────

def desurvey_and_composite(
    intervals_df: pd.DataFrame,
    step_m: float = 5.0,
) -> pd.DataFrame:
    """
    Convert drillhole intervals into 3-D composite points.

    Each interval is split into *step_m*-metre segments; the mid-point of
    each segment is projected in 3-D using the recorded Dip/Azimuth.

    Returns
    -------
    DataFrame with columns:
        Hole_ID, X, Y, Z, Depth_m, Rock type, SIMPLE_STRAT, ASSOCIATION
    """
    records = []
    safe = intervals_df.rename(columns={"Rock type": "Rock_type"})

    for row in safe.itertuples(index=False):
        f_m, t_m = float(row.From), float(row.To)
        dip_rad = math.radians(float(row.Dip))
        az_rad = math.radians(float(row.Azimuth))
        horiz = math.cos(dip_rad)
        dx = horiz * math.sin(az_rad)
        dy = horiz * math.cos(az_rad)
        dz = math.sin(dip_rad)

        n_steps = max(1, int(math.ceil((t_m - f_m) / step_m)))
        edges = np.linspace(f_m, t_m, n_steps + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])

        e0, n0, rl0 = float(row.Easting), float(row.Northing), float(row.RL)
        for m in mids:
            records.append((
                row.Hole_ID,
                e0 + m * dx,
                n0 + m * dy,
                rl0 + m * dz,
                m,
                row.Rock_type,
                row.SIMPLE_STRAT,
                row.ASSOCIATION,
            ))

    return pd.DataFrame(
        records,
        columns=[
            "Hole_ID", "X", "Y", "Z", "Depth_m",
            "Rock type", "SIMPLE_STRAT", "ASSOCIATION",
        ],
    )


def add_depth_features(
    comp_df: pd.DataFrame,
    topo_surface: TopographySurface,
) -> pd.DataFrame:
    """
    Add ``Topo_RL`` and ``Depth_Below_Surf`` columns to composite data.

    ``Depth_Below_Surf = max(0, RL_surface(X,Y) - Z)``
    """
    comp_df = comp_df.copy()
    comp_df["Topo_RL"] = topo_surface.predict(comp_df[["X", "Y"]].values)
    comp_df["Depth_Below_Surf"] = np.maximum(
        0.0, comp_df["Topo_RL"] - comp_df["Z"]
    )
    return comp_df
