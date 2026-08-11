"""IH-ABMIL PatchPath: per-patch hierarchical probs and slide aggregation."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def compute_patch_conditional_logits(
  *,
  patch_primary_log_prob: torch.Tensor,
  patch_secondary_log_prob: Dict[str, torch.Tensor],
  primary_head_keys: Sequence[str],
  secondary_global_parent_idx: Sequence[int],
  secondary_global_local_idx: Sequence[int],
  global_secondary_num_classes: int,
) -> torch.Tensor:
  """Vectorized conditional logits per patch: [N, G]."""
  num_patches = int(patch_primary_log_prob.shape[0])
  device = patch_primary_log_prob.device
  dtype = patch_primary_log_prob.dtype
  if global_secondary_num_classes <= 0:
    return torch.zeros((num_patches, 0), dtype=dtype, device=device)

  conditional_logits = torch.zeros(
    (num_patches, global_secondary_num_classes),
    dtype=dtype,
    device=device,
  )
  for global_idx, (parent_idx, local_idx) in enumerate(
    zip(secondary_global_parent_idx, secondary_global_local_idx)
  ):
    parent_key = primary_head_keys[int(parent_idx)]
    conditional_logits[:, global_idx] = (
      patch_primary_log_prob[:, int(parent_idx)]
      + patch_secondary_log_prob[parent_key][:, int(local_idx)]
    )
  return conditional_logits


def _normalize_branch_attention(attention: torch.Tensor, num_patches: int) -> torch.Tensor:
  attention = attention.float()
  if attention.ndim == 1 and attention.numel() == num_patches * 4:
    attention = attention.reshape(num_patches, -1)
  if attention.ndim != 2:
    raise ValueError(f"CLAM-MB4 attention must be [N,4], got {attention.shape}")
  if attention.shape[0] != num_patches:
    raise ValueError(
      f"CLAM-MB4 attention rows {attention.shape[0]} != num patches {num_patches}"
    )
  return attention


def compute_clam_mb4_patch_path_outputs(
  *,
  patch_embeddings: torch.Tensor,
  attention: torch.Tensor,
  secondary_heads: torch.nn.ModuleDict,
  primary_head_keys: Sequence[str],
  secondary_global_parent_idx: Sequence[int],
  secondary_global_local_idx: Sequence[int],
  global_secondary_num_classes: int,
) -> Dict[str, torch.Tensor]:
  """CLAM-MB4 PatchPath: primary from branch attentions; secondary on patch embeddings."""
  if patch_embeddings.ndim != 2:
    raise ValueError(f"patch_embeddings must be [N,K], got {patch_embeddings.shape}")
  num_patches = int(patch_embeddings.shape[0])
  attention = _normalize_branch_attention(attention, num_patches)
  patch_primary_softmax = torch.softmax(attention, dim=-1)

  patch_secondary_logits = {
    name: secondary_heads[name](patch_embeddings) for name in primary_head_keys
  }
  patch_secondary_softmax = {
    k: torch.softmax(v, dim=-1) for k, v in patch_secondary_logits.items()
  }

  patch_marginal_softmax = torch.zeros(
    (num_patches, global_secondary_num_classes),
    dtype=patch_embeddings.dtype,
    device=patch_embeddings.device,
  )
  for global_idx, (parent_idx, local_idx) in enumerate(
    zip(secondary_global_parent_idx, secondary_global_local_idx)
  ):
    parent_key = primary_head_keys[int(parent_idx)]
    patch_marginal_softmax[:, global_idx] = (
      patch_primary_softmax[:, int(parent_idx)]
      * patch_secondary_softmax[parent_key][:, int(local_idx)]
    )

  patch_primary_log_prob = torch.log(patch_primary_softmax.clamp_min(1e-12))
  patch_secondary_log_prob = {
    k: torch.log(v.clamp_min(1e-12)) for k, v in patch_secondary_softmax.items()
  }
  patch_conditional_logits = compute_patch_conditional_logits(
    patch_primary_log_prob=patch_primary_log_prob,
    patch_secondary_log_prob=patch_secondary_log_prob,
    primary_head_keys=primary_head_keys,
    secondary_global_parent_idx=secondary_global_parent_idx,
    secondary_global_local_idx=secondary_global_local_idx,
    global_secondary_num_classes=global_secondary_num_classes,
  )
  patch_conditional_softmax = torch.softmax(patch_conditional_logits, dim=-1)

  alpha_scalar = attention.max(dim=-1).values
  alpha_scalar = alpha_scalar / alpha_scalar.sum().clamp_min(1e-12)
  slide_primary_from_patches = aggregate_patch_probs(alpha_scalar, patch_primary_softmax)
  slide_marginal_from_patches = aggregate_patch_probs(alpha_scalar, patch_marginal_softmax)
  slide_conditional_from_patches = aggregate_patch_probs(alpha_scalar, patch_conditional_softmax)

  return dict(
    patch_primary_softmax=patch_primary_softmax,
    patch_marginal_softmax=patch_marginal_softmax,
    patch_conditional_softmax=patch_conditional_softmax,
    slide_primary_from_patches=slide_primary_from_patches,
    slide_marginal_from_patches=slide_marginal_from_patches,
    slide_conditional_from_patches=slide_conditional_from_patches,
  )


def compute_patch_path_outputs(
  *,
  patch_embeddings: torch.Tensor,
  attention: torch.Tensor,
  primary_head: torch.nn.Module,
  marginal_head: torch.nn.Module,
  secondary_heads: torch.nn.ModuleDict,
  primary_head_keys: Sequence[str],
  secondary_global_parent_idx: Sequence[int],
  secondary_global_local_idx: Sequence[int],
  global_secondary_num_classes: int,
) -> Dict[str, torch.Tensor]:
  """
  Run instance heads on patch embeddings [N, K].

  Returns per-patch softmax tensors and attention-weighted slide aggregates.
  """
  if patch_embeddings.ndim != 2:
    raise ValueError(f"patch_embeddings must be [N,K], got {patch_embeddings.shape}")
  attention = attention.reshape(-1).float()
  if attention.numel() != patch_embeddings.shape[0]:
    if attention.numel() == patch_embeddings.shape[0] * 4:
      attention = attention.reshape(-1, 4).max(dim=-1).values
    else:
      raise ValueError(
        f"attention length {attention.numel()} != num patches {patch_embeddings.shape[0]}"
      )
  attention = attention / attention.sum().clamp_min(1e-12)

  patch_primary_logits = primary_head(patch_embeddings)
  patch_marginal_logits = marginal_head(patch_embeddings)
  patch_secondary_logits = {
    name: secondary_heads[name](patch_embeddings) for name in primary_head_keys
  }

  patch_primary_softmax = torch.softmax(patch_primary_logits, dim=-1)
  patch_marginal_softmax = torch.softmax(patch_marginal_logits, dim=-1)

  patch_primary_log_prob = F.log_softmax(patch_primary_logits, dim=-1)
  patch_secondary_log_prob = {
    k: F.log_softmax(v, dim=-1) for k, v in patch_secondary_logits.items()
  }
  patch_conditional_logits = compute_patch_conditional_logits(
    patch_primary_log_prob=patch_primary_log_prob,
    patch_secondary_log_prob=patch_secondary_log_prob,
    primary_head_keys=primary_head_keys,
    secondary_global_parent_idx=secondary_global_parent_idx,
    secondary_global_local_idx=secondary_global_local_idx,
    global_secondary_num_classes=global_secondary_num_classes,
  )
  patch_conditional_softmax = torch.softmax(patch_conditional_logits, dim=-1)

  slide_primary_from_patches = aggregate_patch_probs(attention, patch_primary_softmax)
  slide_marginal_from_patches = aggregate_patch_probs(attention, patch_marginal_softmax)
  slide_conditional_from_patches = aggregate_patch_probs(attention, patch_conditional_softmax)

  return dict(
    patch_primary_softmax=patch_primary_softmax,
    patch_marginal_softmax=patch_marginal_softmax,
    patch_conditional_softmax=patch_conditional_softmax,
    slide_primary_from_patches=slide_primary_from_patches,
    slide_marginal_from_patches=slide_marginal_from_patches,
    slide_conditional_from_patches=slide_conditional_from_patches,
  )


def aggregate_patch_probs(
  attention: torch.Tensor,
  patch_probs: torch.Tensor,
) -> torch.Tensor:
  """Attention-weighted mean: sum_i alpha_i * p_i(c)."""
  alpha = attention.reshape(-1, 1).float()
  if alpha.shape[0] != patch_probs.shape[0]:
    if alpha.numel() == patch_probs.shape[0] * patch_probs.shape[1]:
      alpha = alpha.reshape(patch_probs.shape[0], -1).max(dim=-1).values.reshape(-1, 1)
    else:
      raise ValueError(
        f"attention rows {alpha.shape[0]} != patch rows {patch_probs.shape[0]}"
      )
  alpha = alpha / alpha.sum().clamp_min(1e-12)
  return (alpha * patch_probs.float()).sum(dim=0)


def compute_patch_saliency(
  attention: torch.Tensor,
  patch_conditional_probs: torch.Tensor,
  *,
  base_saliency: str = "pred_slide_class",
  pred_slide_class: Optional[int] = None,
) -> torch.Tensor:
  """Per-patch scalar saliency [N] for unified heatmap."""
  alpha = attention.reshape(-1).float()
  probs = patch_conditional_probs.float()
  if base_saliency == "max_conditional":
    class_prob = probs.max(dim=-1).values
  elif base_saliency == "pred_slide_class":
    if pred_slide_class is None:
      class_prob = probs.max(dim=-1).values
    else:
      class_prob = probs[:, int(pred_slide_class)]
  else:
    raise ValueError(f"unknown base_saliency: {base_saliency}")
  return alpha * class_prob


def evaluate_bag_patch_consistency(
  bag_softmax: torch.Tensor,
  patch_agg_softmax: torch.Tensor,
  *,
  threshold: float = 0.15,
) -> Dict[str, Any]:
  """
  Compare BagPath vs PatchPath slide distributions.

  Flag when max_c |bag(c) - patch_agg(c)| > threshold.
  """
  bag = bag_softmax.reshape(-1).float().cpu()
  patch = patch_agg_softmax.reshape(-1).float().cpu()
  if bag.numel() == 0 or patch.numel() == 0:
    return dict(
      consistent=True,
      max_l1_diff=0.0,
      bag_top1=-1,
      patch_top1=-1,
      top1_match=True,
    )
  diff = (bag - patch).abs()
  max_l1 = float(diff.max().item())
  bag_top1 = int(bag.argmax().item())
  patch_top1 = int(patch.argmax().item())
  return dict(
    consistent=max_l1 <= float(threshold),
    max_l1_diff=max_l1,
    bag_top1=bag_top1,
    patch_top1=patch_top1,
    top1_match=bag_top1 == patch_top1,
    threshold=float(threshold),
  )
