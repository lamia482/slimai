"""CLAM-MB4 multi-branch attention neck (HCLAM-MB4)."""
from __future__ import annotations

from typing import List, Tuple

import torch

from slimai.helper.help_build import MODELS
from slimai.models.component.abmil import ABMIL


@MODELS.register_module()
class CLAMMB4(torch.nn.Module):
  """Four parallel gated attention branches for primary classes."""

  def __init__(
    self,
    *,
    input_dim: int,
    hidden_dim: int,
    num_primary_branches: int = 4,
    attention: str = "gated",
    dropout: float = 0.5,
  ):
    super().__init__()
    self.input_dim = int(input_dim)
    self.hidden_dim = int(hidden_dim)
    self.num_primary_branches = int(num_primary_branches)
    self.branches = torch.nn.ModuleList(
      [
        ABMIL(
          input_dim=input_dim,
          hidden_dim=hidden_dim,
          attention=attention,
          dropout=dropout,
        )
        for _ in range(self.num_primary_branches)
      ]
    )
    self.branch_scorers = torch.nn.ModuleList(
      [torch.nn.Linear(hidden_dim, 1) for _ in range(self.num_primary_branches)]
    )
    return

  def _forward_single_bag(
    self,
    bag: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    z_branches = []
    alpha_cols = []
    branch_logits = []
    for branch_idx, branch in enumerate(self.branches):
      z, alpha, _ = branch([bag])
      z_k = z[0]
      z_branches.append(z_k)
      alpha_cols.append(alpha[0])
      branch_logits.append(self.branch_scorers[branch_idx](z_k).squeeze(-1))
    alphas_primary = torch.stack(alpha_cols, dim=-1)
    z_stack = torch.stack(z_branches, dim=0)
    z_fuse = z_stack.reshape(-1)
    primary_logits = torch.stack(branch_logits, dim=-1)
    return z_fuse, alphas_primary, alphas_primary, z_stack, primary_logits

  def forward_with_branches(self, x: List[torch.Tensor]):
    """Return z_fuse, attentions, logits, z_branches, primary_branch_logits."""
    batch_z_fuse = []
    batch_alphas = []
    batch_logits = []
    batch_z_branches = []
    batch_primary_logits = []
    for bag in x:
      z_fuse, alphas, logits, z_stack, primary_logits = self._forward_single_bag(bag)
      batch_z_fuse.append(z_fuse)
      batch_alphas.append(alphas)
      batch_logits.append(logits)
      batch_z_branches.append(z_stack)
      batch_primary_logits.append(primary_logits)
    return (
      torch.stack(batch_z_fuse),
      batch_alphas,
      batch_logits,
      batch_z_branches,
      torch.stack(batch_primary_logits),
    )

  def forward(self, x: List[torch.Tensor]):
    z_fuse, alphas, logits, _, _ = self.forward_with_branches(x)
    return z_fuse, alphas, logits

  def export_model(self) -> torch.nn.Module:
    return _CLAMMB4Export(self).eval()


class _CLAMMB4Export(torch.nn.Module):
  def __init__(self, source: CLAMMB4):
    super().__init__()
    self.branches = torch.nn.ModuleList([b.export_model() for b in source.branches])
    self.branch_scorers = torch.nn.ModuleList(list(source.branch_scorers))
    return

  def forward(self, embedding_arr: torch.Tensor):
    z_list = []
    alpha_list = []
    branch_logits = []
    for branch_idx, branch in enumerate(self.branches):
      z, alpha, _ = branch(embedding_arr)
      z_list.append(z)
      alpha_list.append(alpha)
      branch_logits.append(self.branch_scorers[branch_idx](z).squeeze(-1))
    alphas_primary = torch.stack(alpha_list, dim=-1)
    z_fuse = torch.cat(z_list, dim=0)
    primary_branch_logits = torch.stack(branch_logits, dim=-1)
    if primary_branch_logits.dim() == 2 and primary_branch_logits.shape[0] == 1:
      primary_branch_logits = primary_branch_logits.squeeze(0)
    return z_fuse, alphas_primary, alphas_primary, primary_branch_logits
