"""
Label encoding and geological domain compatibility masks.

Implements Rule 1 (Wellmann & Caumon 2018): Stratigraphic superposition —
Cover rocks (Quaternary, Calcrete, Silcrete) stay in the Cover domain;
Basement rocks (Schist, Gneiss, Granite) stay in the Basement domain.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from sklearn.preprocessing import LabelEncoder


# ── Default geological color palette ──────────────────────────────────────

GEOLOGY_COLOR_MAP = {
    # Raw 37-class lithology palette
    "Quaternary sediments": "#f2dc7e",
    "Calcrete":             "#e8cfa6",
    "Silcrete":             "#c99b63",
    "Sandstone":            "#d97736",
    "Schist":               "#3b8c7c",
    "Gneiss":               "#46699e",
    "Granite":              "#c7544f",
    "BIF":                  "#7b2d43",
    "Amphibolite":          "#2d574b",
    "Dolostone":            "#6ca6cd",
    "Quartzite":            "#b8a9c9",
    "Other":                "#8c929a",
    # Grouped 20-class ROCK_TYPE palette
    "Quaternary soil cover (Officer Basin)":                 "#f2dc7e",
    "Permian sediments (Officer Basin)":                     "#e6a12e",
    "Mesozoic sediments (Officer Basin)":                    "#c99b63",
    "Mixed surficial and Permian sediments (Officer Basin)": "#d9c382",
    "Mixed sedimentary rocks (Officer Basin)":               "#b5895a",
    "Sandstone (Throssell Range Group)":                     "#d97736",
    "Sandstone (Lamil Group)":                               "#e08b4f",
    "Sandstone (Yeneena Supergroup)":                        "#c86428",
    "Sandstone (Officer Basin)":                             "#b8581f",
    "Sandstone (Pindinyah Formation)":                       "#f0a868",
    "Dolostone (Lamil Group)":                               "#6ca6cd",
    "Dolostone (Officer Basin)":                             "#4f8eb8",
    "Limestone (Lamil Group)":                               "#87ceeb",
    "Shale (Lamil Group)":                                   "#7f8c8d",
    "Metasediment (Rudall Complex)":                         "#3b8c7c",
    "Metasediment (Lamil Group)":                            "#2e6f63",
    "Orthogneiss (Rudall Complex)":                          "#46699e",
    "Granite (Officer Basin)":                               "#c7544f",
    "Dykes (Officer Basin)":                                 "#2d574b",
    "Others (Officer Basin)":                                "#8c929a",
}

FALLBACK_PALETTE = [
    "#2b5c8f", "#e6a12e", "#2e8b57", "#c44536",
    "#7a5195", "#8c564b", "#d972b0", "#6c757d",
]


def encode_labels(
    comp_df: pd.DataFrame,
    min_holes_per_class: int = 5,
) -> Tuple[pd.DataFrame, LabelEncoder, List[str]]:
    """
    Encode rock-type labels; rare types (< *min_holes_per_class* boreholes)
    are consolidated into ``'Other'``.

    Adds columns ``Target_Label``, ``y`` (encoded lithology), and
    ``y_strat`` (0 = Cover, 1 = Basement).

    Returns
    -------
    comp_df : DataFrame
        Updated composite DataFrame.
    le : LabelEncoder
        Fitted encoder (classes_ = class names in label order).
    class_names : list[str]
        Ordered class names.
    """
    comp_df = comp_df.copy()

    hole_support = comp_df.groupby("Rock type")["Hole_ID"].nunique()
    valid_classes = hole_support[hole_support >= min_holes_per_class].index.tolist()

    comp_df["Target_Label"] = np.where(
        comp_df["Rock type"].isin(valid_classes),
        comp_df["Rock type"],
        "Other",
    )

    le = LabelEncoder()
    comp_df["y"] = le.fit_transform(comp_df["Target_Label"])
    comp_df["y_strat"] = (comp_df["SIMPLE_STRAT"] == "basement").astype(np.int64)

    class_names = list(le.classes_)
    return comp_df, le, class_names


def build_domain_masks(
    comp_df: pd.DataFrame,
    class_names: List[str],
    threshold: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build Cover / Basement geological compatibility masks.

    A class is *allowed* in a domain if ≥ ``threshold`` of its logged
    occurrences belong there.

    Returns
    -------
    cover_mask, basement_mask : ndarray of float32, shape (num_classes,)
        Binary masks (1.0 = allowed, 0.0 = forbidden).
    """
    ct = (
        pd.crosstab(comp_df["Target_Label"], comp_df["SIMPLE_STRAT"])
        .reindex(class_names, fill_value=0)
    )
    cover_vals = ct["cover"].values if "cover" in ct.columns else np.zeros(len(class_names))
    basement_vals = ct["basement"].values if "basement" in ct.columns else np.zeros(len(class_names))
    total = np.maximum(cover_vals + basement_vals, 1)
    cover_share = cover_vals / total
    basement_share = basement_vals / total

    cover_mask = (cover_share >= threshold).astype(np.float32)
    basement_mask = (basement_share >= threshold).astype(np.float32)
    return cover_mask, basement_mask


def make_colormap(
    class_names: List[str],
    color_map: dict | None = None,
) -> Tuple[List[str], ListedColormap, BoundaryNorm]:
    """
    Build a consistent discrete colormap for all geological figures.

    Returns
    -------
    colors : list[str]
        Hex color per class.
    cmap : ListedColormap
    norm : BoundaryNorm
    """
    if color_map is None:
        color_map = GEOLOGY_COLOR_MAP
    nc = len(class_names)
    colors = [
        color_map.get(c, FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
        for i, c in enumerate(class_names)
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, nc + 0.5, 1.0), nc)
    return colors, cmap, norm
