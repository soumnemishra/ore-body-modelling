"""
Paterson Province 3D Geological Modeling — Geo-ResAttnCapsNet+ v3 (Rule-Guided)
================================================================================

A structured Python package for high-resolution hierarchical 3D geological
modeling using depth-aware stratigraphic gating, topography clipping, distance
masking, and smooth 3D horizons.

Based on:
  - He et al. (Measurement, 2025) — Geo-ResAttnCapsNet+
  - Wellmann & Caumon (Advances in Geophysics, 2018) — 3D Structural Geological
    Models: Concepts, Methods, and Uncertainties

Modules:
  data/           Data loading, desurveying, compositing, topography fitting
  models/         Neural network architectures (GeoResAttnCapsNet+, capsule layers)
  training/       Training loops, validation, cross-validation
  postprocessing/ 3D volume construction, smoothing, masking, uncertainty
  visualization/  2D cross-sections, 3D interactive HTML, compliance reports
"""

__version__ = "3.0.0"
