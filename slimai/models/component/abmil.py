from typing import List, Tuple

import torch
import torch.nn.functional as F
from slimai.helper.help_build import MODELS


__all__ = [
  "ABMIL",
]


@MODELS.register_module()
class ABMIL(torch.nn.Module):
  """
  Attention-Based Multiple Instance Learning (ABMIL) module.

  This module implements attention-based pooling for multiple instance learning,
  which assigns attention weights to instances and computes a weighted average.
  """

  def __init__(
    self,
    *,
    input_dim,
    hidden_dim,
    dropout=0.1,
    attention=None,
    keep_size_hat=False,
    attention_temperature=1.0,
    **kwargs,
  ):
    super().__init__()
    self.keep_size_hat = keep_size_hat
    self.attention_temperature = attention_temperature
    self.input_dim = input_dim
    self.dropout = torch.nn.Dropout(dropout)
    assert attention in [None, "gated"], (
      f"attention must be None or 'gated', but got {attention}"
    )
    self.attention = attention
    self.attention_V = torch.nn.Sequential(
      torch.nn.Linear(input_dim, hidden_dim),
      torch.nn.Tanh(),
    )
    if attention == "gated":
      self.attention_U = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.Sigmoid(),
      )
    else:
      self.attention_U = None
    self.attention_W = torch.nn.Linear(hidden_dim, 1)
    return

  def _compute_attention(
    self,
    embeddings: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(weights_1d, logits_1d, weights_bmm)`` for ``embeddings [1,N,K]``."""
    A_V = self.attention_V(embeddings)
    if self.attention_U is not None:
      A = A_V * self.attention_U(embeddings)
    else:
      A = A_V
    A_W = self.dropout(self.attention_W(A)).transpose(1, 2)
    if self.attention_temperature is not None:
      logits_1d = (A_W / self.attention_temperature).squeeze(0).squeeze(0)
      weights_1d = F.softmax(logits_1d, dim=-1)
    else:
      logits_1d = A_W.squeeze(0).squeeze(0)
      weights_1d = torch.sigmoid(logits_1d)
    weights_bmm = weights_1d.unsqueeze(0).unsqueeze(0)
    return weights_1d, logits_1d, weights_bmm

  def _forward_single_bag(
    self,
    _x: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _x = _x.view(-1, self.input_dim)
    num_patches = _x.shape[0]
    embeddings = _x.unsqueeze(0)
    attention_weights, attention_logits, weights_bmm = self._compute_attention(embeddings)
    bag_embedding = torch.bmm(weights_bmm, embeddings).squeeze(0).squeeze(0)
    if self.keep_size_hat:
      size_feat = torch.log10(
        torch.tensor([num_patches], device=bag_embedding.device).float()
      )
      bag_embedding = torch.cat([bag_embedding, size_feat], dim=0)
    return bag_embedding, attention_weights, attention_logits

  def forward(self, x: List[torch.Tensor]):
    batch_embeddings = []
    batch_attention_weights = []
    batch_attention_logits = []
    for _x in x:
      bag_embedding, attention_weights, attention_logits = self._forward_single_bag(_x)
      batch_embeddings.append(bag_embedding)
      batch_attention_weights.append(attention_weights)
      batch_attention_logits.append(attention_logits)
    return (
      torch.stack(batch_embeddings),
      batch_attention_weights,
      batch_attention_logits,
    )

  def export_model(self) -> torch.nn.Module:
    return _ABMILExport(self).eval()


class _ABMILExport(torch.nn.Module):
  """Single-bag ABMIL export: input ``embedding_arr [N,K]``."""

  def __init__(self, source: ABMIL):
    super().__init__()
    self.abmil = source
    return

  def forward(self, embedding_arr: torch.Tensor):
    return self.abmil._forward_single_bag(embedding_arr)
