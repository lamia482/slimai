"""Atlas labeled regions: hotspot clustering and contour extraction."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _patch_centroid(coord: Sequence[float], default_size: float = 256.0) -> Tuple[float, float]:
  if len(coord) >= 4:
    x, y, w, h = float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])
    return x + w * 0.5, y + h * 0.5
  if len(coord) >= 2:
    return float(coord[0]), float(coord[1])
  return 0.0, 0.0


def _patch_size(coord: Sequence[float], default_size: float = 256.0) -> float:
  if len(coord) >= 4:
    return max(float(coord[2]), float(coord[3]), 1.0)
  return default_size


def _union_find_cluster(
  hot_indices: List[int],
  centroids: List[Tuple[float, float]],
  step: float,
) -> List[List[int]]:
  if not hot_indices:
    return []
  parent = {idx: idx for idx in hot_indices}

  def find(x: int) -> int:
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  def union(a: int, b: int) -> None:
    ra, rb = find(a), find(b)
    if ra != rb:
      parent[rb] = ra

  threshold = 1.5 * step
  for i, idx_i in enumerate(hot_indices):
    cx_i, cy_i = centroids[idx_i]
    for idx_j in hot_indices[i + 1:]:
      cx_j, cy_j = centroids[idx_j]
      dist = ((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2) ** 0.5
      if dist < threshold:
        union(idx_i, idx_j)

  groups: Dict[int, List[int]] = defaultdict(list)
  for idx in hot_indices:
    groups[find(idx)].append(idx)
  return list(groups.values())


def _rect_contour(coord: Sequence[float]) -> List[List[float]]:
  if len(coord) >= 4:
    x, y, w, h = float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])
    return [
      [x, y],
      [x + w, y],
      [x + w, y + h],
      [x, y + h],
    ]
  if len(coord) >= 2:
    x, y = float(coord[0]), float(coord[1])
    return [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]]
  return []


def _region_bbox(patch_coords: List[Sequence[float]], indices: List[int]) -> List[float]:
  xs, ys = [], []
  for idx in indices:
    coord = patch_coords[idx]
    if len(coord) >= 4:
      x, y, w, h = float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])
      xs.extend([x, x + w])
      ys.extend([y, y + h])
    elif len(coord) >= 2:
      xs.append(float(coord[0]))
      ys.append(float(coord[1]))
  if not xs:
    return [0.0, 0.0, 0.0, 0.0]
  return [min(xs), min(ys), max(xs), max(ys)]


def _morph_close_mask(mask: np.ndarray, kernel: int) -> np.ndarray:
  try:
    import cv2
  except ImportError:
    return mask
  if kernel <= 1:
    return mask
  k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
  return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)


def _contour_from_patches(
  patch_coords: List[Sequence[float]],
  indices: List[int],
  *,
  grid_step: float,
  smooth: str = "morph_close",
  close_kernel_ratio: float = 1.5,
) -> List[List[float]]:
  if not indices:
    return []
  bbox = _region_bbox(patch_coords, indices)
  x0, y0, x1, y1 = bbox
  if x1 <= x0 or y1 <= y0:
    return _rect_contour(patch_coords[indices[0]])

  cell = max(int(grid_step), 1)
  w_cells = max(int((x1 - x0) / cell) + 2, 4)
  h_cells = max(int((y1 - y0) / cell) + 2, 4)
  mask = np.zeros((h_cells, w_cells), dtype=np.uint8)
  for idx in indices:
    coord = patch_coords[idx]
    if len(coord) < 4:
      continue
    px, py, pw, ph = float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])
    gx0 = int((px - x0) / cell)
    gy0 = int((py - y0) / cell)
    gx1 = int((px + pw - x0) / cell) + 1
    gy1 = int((py + ph - y0) / cell) + 1
    mask[gy0:gy1, gx0:gx1] = 1

  if smooth == "morph_close":
    kernel = max(int(close_kernel_ratio * 2), 3)
    mask = _morph_close_mask(mask, kernel)

  try:
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
      largest = max(contours, key=cv2.contourArea)
      pts = largest.reshape(-1, 2).astype(np.float64)
      pts[:, 0] = pts[:, 0] * cell + x0
      pts[:, 1] = pts[:, 1] * cell + y0
      return [[float(p[0]), float(p[1])] for p in pts]
  except ImportError:
    pass

  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ]


def build_hot_regions(
  *,
  saliency: Sequence[float],
  patch_conditional_probs: Sequence[Sequence[float]],
  coords: Sequence[Sequence[float]],
  class_names_primary: Sequence[str],
  class_names_secondary: Sequence[str],
  secondary_global_parent_idx: Sequence[int],
  pred_slide_conditional: Optional[int] = None,
  hotspot_quantile: float = 0.90,
  min_region_patches: int = 5,
  max_regions: int = 12,
  contour_style: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
  """Cluster hot patches into labeled regions with contours."""
  contour_style = contour_style or {}
  smooth = str(contour_style.get("smooth", "morph_close"))
  close_kernel_ratio = float(contour_style.get("close_kernel_ratio", 1.5))

  n = len(saliency)
  if n == 0 or len(coords) == 0:
    return []

  sal = np.asarray(saliency, dtype=np.float64)
  valid = np.isfinite(sal)
  if not valid.any():
    return []

  tau = float(np.quantile(sal[valid], hotspot_quantile))
  hot_mask = sal >= tau
  hot_indices = [i for i in range(n) if hot_mask[i]]

  sizes = [_patch_size(coords[i]) for i in range(n)]
  step = float(np.median(sizes)) if sizes else 256.0
  centroids = [_patch_centroid(coords[i]) for i in range(n)]

  patch_labels = []
  for probs in patch_conditional_probs:
    if not probs:
      patch_labels.append(0)
      continue
    arr = np.asarray(probs, dtype=np.float64)
    patch_labels.append(int(arr.argmax()))

  clusters = _union_find_cluster(hot_indices, centroids, step)
  clusters = [c for c in clusters if len(c) >= min_region_patches]
  if not clusters:
    return []

  cluster_scores = []
  for cluster in clusters:
    score = float(np.mean([sal[i] for i in cluster]))
    cluster_scores.append((score, cluster))
  cluster_scores.sort(key=lambda x: -x[0])
  cluster_scores = cluster_scores[:max_regions]

  regions: List[Dict[str, Any]] = []
  for region_id, (region_score, cluster) in enumerate(cluster_scores):
    votes: Dict[int, float] = defaultdict(float)
    weight_sum = 0.0
    for idx in cluster:
      w = float(sal[idx])
      g = patch_labels[idx]
      votes[g] += w
      weight_sum += w
    if not votes:
      continue
    g_star = max(votes.keys(), key=lambda g: votes[g])
    vote_score = votes[g_star] / max(weight_sum, 1e-12)

    parent_idx = int(secondary_global_parent_idx[g_star]) if g_star < len(secondary_global_parent_idx) else 0
    primary_name = class_names_primary[parent_idx] if parent_idx < len(class_names_primary) else ""
    secondary_name = class_names_secondary[g_star] if g_star < len(class_names_secondary) else ""

    contour = _contour_from_patches(
      list(coords),
      cluster,
      grid_step=step,
      smooth=smooth,
      close_kernel_ratio=close_kernel_ratio,
    )
    bbox = _region_bbox(list(coords), cluster)
    heterogeneity = (
      pred_slide_conditional is not None
      and int(g_star) != int(pred_slide_conditional)
      and vote_score >= 0.3
    )

    regions.append(
      dict(
        region_id=region_id,
        contour=contour,
        bbox=bbox,
        label_primary=primary_name,
        label_secondary=secondary_name,
        label_global_idx=int(g_star),
        region_score=float(vote_score),
        mean_saliency=float(region_score),
        patch_count=len(cluster),
        patch_ids=list(cluster),
        relation="root",
        parent_region_id=None,
        heterogeneity=bool(heterogeneity),
      )
    )
  return regions
