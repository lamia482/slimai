import numpy as np
import pytest

from slimai.explain.atlas_regions import build_hot_regions


def test_build_hot_regions_basic():
  n = 20
  saliency = [0.1] * 10 + [0.9] * 10
  coords = [[i * 256, 0, 256, 256] for i in range(n)]
  probs = []
  for i in range(n):
    row = [0.0] * 17
    row[12 if i >= 10 else 0] = 0.8
    probs.append(row)
  regions = build_hot_regions(
    saliency=saliency,
    patch_conditional_probs=probs,
    coords=coords,
    class_names_primary=["良性病变", "良性肿瘤", "癌前病变", "恶性肿瘤（癌）"],
    class_names_secondary=[f"c{j}" for j in range(17)],
    secondary_global_parent_idx=[3] * 17,
    pred_slide_conditional=12,
    hotspot_quantile=0.5,
    min_region_patches=3,
    max_regions=5,
  )
  assert len(regions) >= 1
  assert regions[0]["patch_count"] >= 3


def test_build_hot_regions_empty():
  assert build_hot_regions(
    saliency=[],
    patch_conditional_probs=[],
    coords=[],
    class_names_primary=[],
    class_names_secondary=[],
    secondary_global_parent_idx=[],
  ) == []
