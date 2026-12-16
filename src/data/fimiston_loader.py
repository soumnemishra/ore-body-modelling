"""
Fimiston dataset loading, lithology domain harmonization, and cumulative 3-D
downhole desurveying & compositing.

Handles ``Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx``
(sheet ``MasterSheet``), which contains:
  - Downhole-varying Dip & Azimuth surveys per borehole
  - Daughter/wedge hole ``GGGD053B`` branching off ``GGGD053`` at 748.1 m
  - Continuous gold assay grades (``Au_mean_ppm``) and ``Gold_Zone`` labels
"""

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


# Geological grouping of the 19 raw Fimiston lithologies into 7 coherent units
# preserving stratigraphic superposition (Regolith = Cover; Archean units = Basement)
FIMISTON_LITHOLOGY_MAP: Dict[str, str] = {
    "Regolith": "Regolith",
    "Basalt": "Basalt",
    "Dolerite": "Dolerite",
    "Porphyry intrusive": "Porphyry intrusive",
    "Felsic volcanics": "Felsic / Volcano-sedimentary",
    "Felsic volcanic rock": "Felsic / Volcano-sedimentary",
    "Volcano-sedimentary rock": "Felsic / Volcano-sedimentary",
    "Andesite": "Felsic / Volcano-sedimentary",
    "Sediments": "Sediments",
    "Metasediment": "Sediments",
    "Sandstone": "Sediments",
    "Shale": "Sediments",
    "Graywacke": "Sediments",
    "Carbonaceous shale": "Sediments",
    "Chert": "Sediments",
    "Siltstone": "Sediments",
    "Conglomerate": "Sediments",
    "Protomylonite": "Shear / Vein Zone",
    "Mylonite": "Shear / Vein Zone",
    "Fault breccia": "Shear / Vein Zone",
    "Quartz vein": "Shear / Vein Zone",
}

FIMISTON_COLOR_MAP: Dict[str, str] = {
    "Regolith": "#facc15",
    "Basalt": "#1d4ed8",
    "Dolerite": "#10b981",
    "Porphyry intrusive": "#ec4899",
    "Felsic / Volcano-sedimentary": "#9333ea",
    "Felsic volcanic rock": "#a855f7",
    "Volcano-sedimentary rock": "#f97316",
    "Andesite": "#6366f1",
    "Sediments": "#06b6d4",
    "Shear / Vein Zone": "#854d0e",
    "Other": "#8c929a",
}

FIMISTON_SG_MAP: Dict[str, float] = {
    "Regolith": 1.95,
    "Basalt": 2.90,
    "Dolerite": 2.95,
    "Porphyry intrusive": 2.68,
    "Felsic / Volcano-sedimentary": 2.72,
    "Felsic volcanic rock": 2.70,
    "Volcano-sedimentary rock": 2.74,
    "Andesite": 2.76,
    "Sediments": 2.65,
    "Shear / Vein Zone": 2.75,
    "Other": 2.75,
}

STRUCTURAL_VEIN_LITHOLOGIES = {
    "Protomylonite",
    "Mylonite",
    "Fault breccia",
    "Quartz vein",
}

VEIN_TYPE_NAMES: Dict[int, str] = {
    0: "No Vein",
    1: "Quartz Veins",
    2: "Carbonate Veins",
    3: "Quartz-Carbonate Veins",
}


def load_fimiston_data(
    data_dir: str | Path,
    filename: str = "Fimiston_mastersheet_with_Dip_Azimuth_None_Lat_Long_new data.xlsx",
    sheet_name: str = "MasterSheet",
    group_lithologies: bool = True,
    remove_shear_from_lithology: bool = False,
    separate_felsic_volcano_sed: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """
    Load and standardize the Fimiston MasterSheet workbook.

    Returns
    -------
    df : DataFrame
        Standardized interval data with ``Hole_ID``, ``From``, ``To``,
        ``Easting``, ``Northing``, ``RL``, ``Dip``, ``Azimuth``,
        ``Rock type``, ``Raw_Lithology``, ``SIMPLE_STRAT``, ``ASSOCIATION``,
        ``Au_mean_ppm``, and ``Gold_Zone``.
    area_label : str
    """
    path = Path(data_dir) / filename
    raw = pd.read_excel(path, sheet_name=sheet_name)
    df = raw.copy()

    df = df.rename(
        columns={
            "AMG_E": "Easting",
            "AMG_N": "Northing",
            "Local_RL": "RL",
            "Easting (X)": "Easting",
            "Northing (Y)": "Northing",
            "Z collar": "RL",
            "Lithology": "Raw_Lithology",
            "Au (ppm)": "Au_mean_ppm",
            "Alteration zone": "Alteration",
            "Interval Length_m": "Interval_Length_m",
            "Shear intensity": "Shear_intensity",
            "Alteration intensity": "Alteration_intensity",
            "Sulfide intensity": "Sulfide_intensity",
            "Vein data": "Vein_data",
            "Vein occurance": "Vein_occurrence",
            "Vein occurrence": "Vein_occurrence",
            "Vein type": "Vein_type",
        }
    )

    df["Hole_ID"] = df["Hole_ID"].astype(str).str.strip()
    df["Raw_Lithology"] = df["Raw_Lithology"].astype(str).str.strip()
    df["From"] = pd.to_numeric(df["From"], errors="coerce")
    df["To"] = pd.to_numeric(df["To"], errors="coerce")
    df = df.sort_values(["Hole_ID", "From"]).reset_index(drop=True)

    lith_map = dict(FIMISTON_LITHOLOGY_MAP)
    if separate_felsic_volcano_sed:
        lith_map["Felsic volcanics"] = "Felsic volcanic rock"
        lith_map["Felsic volcanic rock"] = "Felsic volcanic rock"
        lith_map["Volcano-sedimentary rock"] = "Volcano-sedimentary rock"
        lith_map["Andesite"] = "Andesite"

    if group_lithologies:
        df["Rock type"] = df["Raw_Lithology"].map(lith_map).fillna("Other")
        if remove_shear_from_lithology:
            is_struct = df["Raw_Lithology"].isin(STRUCTURAL_VEIN_LITHOLOGIES)
            df.loc[is_struct, "Rock type"] = np.nan
            df["Rock type"] = (
                df.groupby("Hole_ID")["Rock type"]
                .transform(lambda s: s.ffill().bfill())
                .fillna("Basalt")
            )
    else:
        df["Rock type"] = df["Raw_Lithology"]

    # Stratigraphic domain: weathered Regolith = cover, Archean units = basement
    df["SIMPLE_STRAT"] = np.where(
        df["Rock type"] == "Regolith", "cover", "basement"
    )
    df["ASSOCIATION"] = df["Rock type"]
    df["Location"] = "Fimiston (Kalgoorlie)"

    df["From"] = pd.to_numeric(df["From"], errors="coerce")
    df["To"] = pd.to_numeric(df["To"], errors="coerce")
    df["Dip"] = pd.to_numeric(df["Dip"], errors="coerce").fillna(-90.0)
    df["Azimuth"] = pd.to_numeric(df["Azimuth"], errors="coerce").fillna(0.0)
    df["Au_mean_ppm"] = (
        pd.to_numeric(df["Au_mean_ppm"], errors="coerce").fillna(0.005).clip(lower=0.0)
    )
    df["Gold_Zone"] = df["Gold_Zone"].fillna("Barren").astype(str).str.strip()
    df["Alteration"] = (
        df["Alteration"].fillna("Unaltered").astype(str).str.strip()
        if "Alteration" in df.columns
        else "Unaltered"
    )

    for col in ("Shear_intensity", "Alteration_intensity", "Sulfide_intensity"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    if "Vein_type" in df.columns:
        df["Vein_type"] = pd.to_numeric(df["Vein_type"], errors="coerce").fillna(0).astype(int)
    else:
        df["Vein_type"] = 0

    if "Vein_occurrence" in df.columns:
        df["Vein_occurrence"] = pd.to_numeric(df["Vein_occurrence"], errors="coerce").fillna(0).astype(int)
    else:
        df["Vein_occurrence"] = (df["Vein_type"] > 0).astype(int)

    if "Vein_data" in df.columns:
        df["Vein_data"] = df["Vein_data"].fillna("No Vein").astype(str).str.strip()
    else:
        df["Vein_data"] = df["Vein_type"].map(VEIN_TYPE_NAMES).fillna("No Vein")

    if "Interval_Length_m" not in df.columns:
        df["Interval_Length_m"] = (df["To"] - df["From"]).clip(lower=0.0)
    else:
        df["Interval_Length_m"] = (
            pd.to_numeric(df["Interval_Length_m"], errors="coerce")
            .fillna(df["To"] - df["From"])
            .clip(lower=0.0)
        )

    df = df[
        (df["To"] > df["From"])
        & df[["Easting", "Northing", "RL"]].notna().all(axis=1)
    ].copy()
    df = df.sort_values(["Hole_ID", "From"]).reset_index(drop=True)

    return df, "Fimiston Gold Deposit (Kalgoorlie)"


def _integrate_hole_trajectory(
    g: pd.DataFrame,
    step_m: float,
    parent_traj: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Integrate 3-D coordinates cumulatively down a borehole using downhole
    Dip/Azimuth intervals and generate <= *step_m* composites.

    Returns (composites_df, trajectory_nodes_df).
    """
    g = g.sort_values("From").reset_index(drop=True)
    e0 = float(g.loc[0, "Easting"])
    n0 = float(g.loc[0, "Northing"])
    rl0 = float(g.loc[0, "RL"])
    f0 = float(g.loc[0, "From"])

    if parent_traj is not None and len(parent_traj) > 0 and f0 > 0:
        # Interpolate parent hole coordinates at the wedge kickoff depth f0
        x = float(np.interp(f0, parent_traj["md"].values, parent_traj["X"].values))
        y = float(np.interp(f0, parent_traj["md"].values, parent_traj["Y"].values))
        z = float(np.interp(f0, parent_traj["md"].values, parent_traj["Z"].values))
        cur_md = f0
    else:
        dip0 = math.radians(float(g.loc[0, "Dip"]))
        az0 = math.radians(float(g.loc[0, "Azimuth"]))
        dx0 = math.cos(dip0) * math.sin(az0)
        dy0 = math.cos(dip0) * math.cos(az0)
        dz0 = math.sin(dip0)
        x = e0 + f0 * dx0
        y = n0 + f0 * dy0
        z = rl0 + f0 * dz0
        cur_md = f0

    nodes = [(cur_md, x, y, z)]
    records = []

    for row in g.itertuples(index=False):
        f_m = float(row.From)
        t_m = float(row.To)
        dip_rad = math.radians(float(row.Dip))
        az_rad = math.radians(float(row.Azimuth))
        horiz = math.cos(dip_rad)
        dx = horiz * math.sin(az_rad)
        dy = horiz * math.cos(az_rad)
        dz = math.sin(dip_rad)

        if f_m > cur_md:
            gap = f_m - cur_md
            x += gap * dx
            y += gap * dy
            z += gap * dz
            cur_md = f_m
            nodes.append((cur_md, x, y, z))

        start_md = cur_md
        seg_len = t_m - start_md
        if seg_len <= 0:
            continue

        n_steps = max(1, int(math.ceil(seg_len / step_m)))
        edges = np.linspace(0.0, seg_len, n_steps + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])

        alt_val = getattr(row, "Alteration", "Unaltered")
        v_occ = int(getattr(row, "Vein_occurrence", 0))
        v_type = int(getattr(row, "Vein_type", 0))
        v_data = str(getattr(row, "Vein_data", "No Vein"))
        sh_int = float(getattr(row, "Shear_intensity", 0.0))
        alt_int = float(getattr(row, "Alteration_intensity", 0.0))
        sul_int = float(getattr(row, "Sulfide_intensity", 0.0))
        for m_rel in mids:
            records.append((
                row.Hole_ID,
                x + m_rel * dx,
                y + m_rel * dy,
                z + m_rel * dz,
                start_md + m_rel,
                row.Rock_type,
                row.Raw_Lithology,
                row.SIMPLE_STRAT,
                row.ASSOCIATION,
                float(row.Au_mean_ppm),
                row.Gold_Zone,
                alt_val,
                v_occ,
                v_type,
                v_data,
                sh_int,
                alt_int,
                sul_int,
            ))

        x += seg_len * dx
        y += seg_len * dy
        z += seg_len * dz
        cur_md = t_m
        nodes.append((cur_md, x, y, z))

    comp_hole = pd.DataFrame(
        records,
        columns=[
            "Hole_ID", "X", "Y", "Z", "Depth_m",
            "Rock type", "Raw_Lithology", "SIMPLE_STRAT", "ASSOCIATION",
            "Au_mean_ppm", "Gold_Zone", "Alteration",
            "Vein_occurrence", "Vein_type", "Vein_data",
            "Shear_intensity", "Alteration_intensity", "Sulfide_intensity",
        ],
    )
    traj_hole = pd.DataFrame(nodes, columns=["md", "X", "Y", "Z"])
    return comp_hole, traj_hole


def desurvey_fimiston_and_composite(
    intervals_df: pd.DataFrame,
    step_m: float = 2.0,
) -> pd.DataFrame:
    """
    Cumulatively desurvey all Fimiston boreholes (supporting downhole-varying
    Dip/Azimuth and wedge/daughter holes such as ``GGGD053B`` from ``GGGD053``)
    and composite into segments of <= *step_m* metres.
    """
    safe = intervals_df.rename(columns={"Rock type": "Rock_type"})
    grouped = {hid: grp for hid, grp in safe.groupby("Hole_ID", sort=True)}

    # Process parent holes before daughter holes (e.g. GGGD053 before GGGD053B)
    hole_order = sorted(
        grouped.keys(),
        key=lambda h: (1 if h.endswith("B") and h[:-1] in grouped else 0, h),
    )

    trajectories: Dict[str, pd.DataFrame] = {}
    comp_parts = []

    for hid in hole_order:
        grp = grouped[hid]
        parent_traj = None
        if hid.endswith("B") and hid[:-1] in trajectories:
            parent_traj = trajectories[hid[:-1]]
        comp_h, traj_h = _integrate_hole_trajectory(grp, step_m=step_m, parent_traj=parent_traj)
        trajectories[hid] = traj_h
        if len(comp_h) > 0:
            comp_parts.append(comp_h)

    return pd.concat(comp_parts, ignore_index=True)
