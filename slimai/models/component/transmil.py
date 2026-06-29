from math import ceil
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from slimai.helper.help_build import MODELS


__all__ = [
  "TransMIL",
  "KTransMIL",
]

ATTENTION_FILL_VALUE = float("-inf")


def _moore_penrose_pinv(x: torch.Tensor, iters: int = 6) -> torch.Tensor:
  abs_x = torch.abs(x)
  col = abs_x.sum(dim=-1)
  row = abs_x.sum(dim=-2)
  z = x.transpose(-1, -2) / (torch.max(col) * torch.max(row))
  identity = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
  identity = identity.unsqueeze(0)
  for _ in range(iters):
    xz = x @ z
    z = 0.25 * z @ (13 * identity - (xz @ (15 * identity - (xz @ (7 * identity - xz)))))
  return z


class _NystromAttention(torch.nn.Module):
  def __init__(
    self,
    *,
    dim: int,
    dim_head: int,
    heads: int,
    num_landmarks: int,
    pinv_iterations: int = 6,
    dropout: float = 0.0,
  ):
    super().__init__()
    inner_dim = heads * dim_head
    self.num_landmarks = num_landmarks
    self.pinv_iterations = pinv_iterations
    self.heads = heads
    self.scale = dim_head ** -0.5
    self.to_qkv = torch.nn.Linear(dim, inner_dim * 3, bias=False)
    self.to_out = torch.nn.Sequential(
      torch.nn.Linear(inner_dim, dim),
      torch.nn.Dropout(dropout),
    )
    return

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, _ = x.shape
    heads = self.heads
    landmarks = self.num_landmarks
    iters = self.pinv_iterations

    remainder = seq_len % landmarks
    padding = 0
    if remainder > 0:
      padding = landmarks - remainder
      x = F.pad(x, (0, 0, padding, 0), value=0.0)

    padded_len = x.shape[1]
    qkv = self.to_qkv(x)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(batch_size, padded_len, heads, -1).transpose(1, 2)
    k = k.view(batch_size, padded_len, heads, -1).transpose(1, 2)
    v = v.view(batch_size, padded_len, heads, -1).transpose(1, 2)
    q = q * self.scale

    group_size = ceil(padded_len / landmarks)
    q_landmarks = q.reshape(batch_size, heads, landmarks, group_size, -1).sum(dim=3)
    k_landmarks = k.reshape(batch_size, heads, landmarks, group_size, -1).sum(dim=3)
    q_landmarks = q_landmarks / group_size
    k_landmarks = k_landmarks / group_size

    sim1 = torch.einsum("bhid,bhjd->bhij", q, k_landmarks)
    sim2 = torch.einsum("bhid,bhjd->bhij", q_landmarks, k_landmarks)
    sim3 = torch.einsum("bhid,bhjd->bhij", q_landmarks, k)

    attn1 = sim1.softmax(dim=-1)
    attn2 = sim2.softmax(dim=-1)
    attn3 = sim3.softmax(dim=-1)
    attn2_inv = _moore_penrose_pinv(attn2, iters)

    out = (attn1 @ attn2_inv) @ (attn3 @ v)
    out = out.transpose(1, 2).reshape(batch_size, padded_len, -1)
    out = self.to_out(out)
    if padding > 0:
      out = out[:, padding:]
    return out


def _resolve_attention_backend(attention_backend: str) -> str:
  if attention_backend in ("dotproduct", "standard"):
    raise ValueError(
      f"TransMIL only supports attention_backend='nystrom', got {attention_backend!r}"
    )
  return attention_backend


class _TransLayer(torch.nn.Module):
  def __init__(
    self,
    *,
    dim: int,
    num_heads: int,
    num_landmarks: Optional[int] = None,
    dropout: float = 0.0,
  ):
    super().__init__()
    self.norm = torch.nn.LayerNorm(dim)
    dim_head = dim // num_heads
    self.attention = _NystromAttention(
      dim=dim,
      dim_head=dim_head,
      heads=num_heads,
      num_landmarks=num_landmarks or dim // 2,
      dropout=dropout,
    )
    return

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.attention(self.norm(x))


class PPEG(torch.nn.Module):
  def __init__(self, dim: int):
    super().__init__()
    self.proj = torch.nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
    self.proj1 = torch.nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
    self.proj2 = torch.nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)
    return

  def forward(self, x: torch.Tensor, side: Union[torch.Tensor, int]) -> torch.Tensor:
    batch_size, _, channels = x.shape
    cls_token = x[:, 0:1]
    feat_token = x[:, 1:]
    cnn_feat = feat_token.transpose(1, 2).reshape(batch_size, channels, side, side)
    cnn_feat = (
      self.proj(cnn_feat)
      + cnn_feat
      + self.proj1(cnn_feat)
      + self.proj2(cnn_feat)
    )
    feat_token = cnn_feat.flatten(2).transpose(1, 2)
    return torch.cat([cls_token, feat_token], dim=1)


def _assert_nystrom_backend(
  attention_backend: str,
  export_attention_backend: str,
) -> None:
  attention_backend = _resolve_attention_backend(attention_backend)
  export_attention_backend = _resolve_attention_backend(export_attention_backend)
  if attention_backend != "nystrom":
    raise ValueError(
      f"TransMIL only supports attention_backend='nystrom', got {attention_backend!r}"
    )
  if export_attention_backend != "nystrom":
    raise ValueError(
      "TransMIL only supports export_attention_backend='nystrom', "
      f"got {export_attention_backend!r}"
    )
  return


@MODELS.register_module()
class TransMIL(torch.nn.Module):
  """
  Transformer-based Multiple Instance Learning neck (TransMIL).

  All submodules are embedded in this file; no external MIL packages required.
  Only Nyström attention is supported for training and export.
  """

  def __init__(
    self,
    *,
    input_dim: int,
    embed_dim: Optional[int] = None,
    num_attention_layers: int = 2,
    num_heads: int = 8,
    dropout: float = 0.1,
    attention_backend: str = "nystrom",
    export_attention_backend: str = "nystrom",
    num_landmarks: Optional[int] = None,
    **kwargs,
  ):
    super().__init__()
    del kwargs
    embed_dim = embed_dim or input_dim
    _assert_nystrom_backend(attention_backend, export_attention_backend)
    assert embed_dim % num_heads == 0, (
      f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
    )

    self.input_dim = input_dim
    self.embed_dim = embed_dim
    self.num_attention_layers = num_attention_layers
    self.num_heads = num_heads
    self.dropout_rate = dropout
    self.num_landmarks = num_landmarks or embed_dim // 2
    self.attention_backend = "nystrom"
    self.export_attention_backend = "nystrom"

    if input_dim == embed_dim:
      self.patch_embed = torch.nn.Identity()
    else:
      self.patch_embed = torch.nn.Linear(input_dim, embed_dim)

    self.cls_token = torch.nn.Parameter(torch.randn(1, 1, embed_dim))
    self.pos_layer = PPEG(dim=embed_dim)
    self.blocks = torch.nn.ModuleList([
      _TransLayer(
        dim=embed_dim,
        num_heads=num_heads,
        num_landmarks=self.num_landmarks,
        dropout=dropout,
      )
      for _ in range(num_attention_layers)
    ])
    self.norm = torch.nn.LayerNorm(embed_dim)
    return

  def _square_pad(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    length = features.size(1)
    side = torch.ceil(torch.sqrt(torch.as_tensor(length, dtype=torch.float32, device=features.device))).long()
    target_len = side * side
    pad_len = target_len - length
    padding = features.new_zeros((features.shape[0], pad_len, features.shape[2]))
    features = torch.cat([features, padding], dim=1)
    return features, side

  def _add_cls_token(self, features: torch.Tensor) -> torch.Tensor:
    batch_size = features.shape[0]
    cls_tokens = self.cls_token.expand(batch_size, -1, -1).to(features.device, features.dtype)
    return torch.cat([cls_tokens, features], dim=1)

  def _apply_trans_layers(
    self,
    features: torch.Tensor,
    side: Union[torch.Tensor, int],
    num_patches: Union[torch.Tensor, int],
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attention_logits = features.new_zeros(num_patches)
    for block_index, block in enumerate(self.blocks):
      features = block(features)
      if block_index == 0:
        cls_token = features[:, 0]
        patch_feats = features[:, 1:1 + num_patches]
        attention_logits = torch.matmul(
          patch_feats, cls_token.unsqueeze(-1)
        ).squeeze(-1).squeeze(0)
        features = self.pos_layer(features, side)
    attention_weights = F.softmax(attention_logits, dim=-1)
    return features, attention_weights, attention_logits

  def _forward_single_bag(
    self,
    x: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.view(-1, self.input_dim)
    num_patches = x.shape[0]
    features = self.patch_embed(x).unsqueeze(0)
    features, side = self._square_pad(features)
    features = self._add_cls_token(features)
    features, attention_weights, attention_logits = self._apply_trans_layers(
      features, side, num_patches
    )
    bag_embedding = self.norm(features)[0, 0]
    return bag_embedding, attention_weights, attention_logits

  def forward(self, x: List[torch.Tensor]):
    batch_embeddings = []
    batch_attention_weights = []
    batch_attention_logits = []
    for bag in x:
      bag_embedding, attention_weights, attention_logits = self._forward_single_bag(bag)
      batch_embeddings.append(bag_embedding)
      batch_attention_weights.append(attention_weights)
      batch_attention_logits.append(attention_logits)
    return (
      torch.stack(batch_embeddings),
      batch_attention_weights,
      batch_attention_logits,
    )

  def export_model(self) -> torch.nn.Module:
    return _TransMILExport(self).eval()


class _TransMILExport(torch.nn.Module):
  """Single-bag TransMIL export: input ``embedding_arr [N,K]``."""

  def __init__(self, source: TransMIL):
    super().__init__()
    self.transmil = source
    return

  def forward(self, embedding_arr: torch.Tensor):
    return self.transmil._forward_single_bag(embedding_arr)


@MODELS.register_module()
class KTransMIL(TransMIL):
  """TransMIL with prototype bucketing + per-class topk -> fixed K sequence."""

  MLP: torch.nn.Module = MODELS.get("MLP")  # type: ignore

  def __init__(
    self,
    *,
    topk: int = 32,
    prototype: int = 32,
    atten_mlp_layers: int = 2,
    atten_mlp_chunk_size: int = 1024,
    atten_act: str = "gelu",
    atten_norm: str = "layer_norm",
    attention_backend: str = "nystrom",
    export_attention_backend: str = "nystrom",
    **kwargs,
  ):
    _assert_nystrom_backend(attention_backend, export_attention_backend)
    super().__init__(
      attention_backend=attention_backend,
      export_attention_backend=export_attention_backend,
      **kwargs,
    )
    self.topk = topk
    self.prototype = prototype
    assert atten_mlp_chunk_size > 0, (
      f"atten_mlp_chunk_size must be positive, got {atten_mlp_chunk_size}"
    )
    self.atten_mlp_chunk_size = atten_mlp_chunk_size
    hidden = self.embed_dim // self.num_heads
    self.atten_weight = self.MLP(
      input_dim=self.embed_dim,
      output_dim=prototype,
      hidden_dim=hidden,
      bottleneck_dim=hidden,
      n_layer=atten_mlp_layers,
      act=atten_act,
      norm=atten_norm,
      dropout=self.dropout_rate,
    )
    return

  def _run_atten_mlp(
    self,
    patch_feats: torch.Tensor,
    atten_module: torch.nn.Module,
  ) -> torch.Tensor:
    """Run atten_weight MLP in chunks to reduce peak activation memory on large bags."""
    num_patches = patch_feats.size(0)
    chunk_size = self.atten_mlp_chunk_size
    if num_patches <= chunk_size:
      return atten_module(patch_feats)

    outputs = []
    for start in range(0, num_patches, chunk_size):
      end = min(start + chunk_size, num_patches)
      outputs.append(atten_module(patch_feats[start:end]))
    return torch.cat(outputs, dim=0)

  def _topk_per_prototype_columns(
    self,
    masked_scores: torch.Tensor,
    topk: int,
  ) -> Tuple[torch.Tensor, torch.LongTensor]:
    """Select per-prototype top-K patch scores; equivalent to ``topk(dim=0)``.

    先在末尾拼接 ``topk`` 行 ``-inf``，使行数恒 ``>= topk``，再取 topk。
    这样 ``N < topk`` 时不依赖 Python ``min/pad`` 分支，eager / NPU / ONNX 语义一致。
    """
    num_rows = masked_scores.size(0)
    prototype = masked_scores.size(1)
    inf_pad = masked_scores.new_full((topk, prototype), float("-inf"))
    padded_scores = torch.cat([masked_scores, inf_pad], dim=0)

    if masked_scores.device.type == "npu":
      device = masked_scores.device
      scores_cpu = padded_scores.detach().cpu()
      topk_scores, topk_indices = scores_cpu.topk(topk, dim=0)
      topk_scores = topk_scores.to(device)
      topk_indices = topk_indices.to(device)
    else:
      score_cols = []
      index_cols = []
      for col in range(prototype):
        col_scores = padded_scores[:, col]
        scores, indices = col_scores.topk(topk, dim=0)
        score_cols.append(scores)
        index_cols.append(indices)
      topk_scores = torch.stack(score_cols, dim=1)
      topk_indices = torch.stack(index_cols, dim=1)

    valid_from_idx = topk_indices.lt(num_rows)
    topk_scores = topk_scores.masked_fill(~valid_from_idx, float("-inf"))
    return topk_scores, topk_indices

  def _build_k_tensor(
    self,
    patch_feats: torch.Tensor,
    atten_module: Optional[torch.nn.Module] = None,
  ) -> Tuple[torch.Tensor, torch.LongTensor]:
    """patch_feats [N,D] -> K_tensor [P*topk,D], orig_indices [P*topk]."""
    atten_module = self.atten_weight if atten_module is None else atten_module
    _, embed_dim = patch_feats.shape
    prototype = self.prototype
    topk = self.topk
    device = patch_feats.device

    subclass = self._run_atten_mlp(patch_feats, atten_module)
    labels = subclass.argmax(dim=1)

    class_mask = labels.unsqueeze(1).eq(
      torch.arange(prototype, device=device, dtype=labels.dtype)
    )
    masked_scores = subclass.masked_fill(~class_mask, float("-inf"))

    topk_scores, topk_indices = self._topk_per_prototype_columns(masked_scores, topk)
    valid = topk_scores.isfinite() & topk_scores.gt(float("-inf"))

    num_patches = patch_feats.size(0)
    gather_idx = topk_indices.clamp(min=0, max=max(num_patches - 1, 0)).reshape(-1)
    selected_feats = patch_feats.index_select(0, gather_idx).view(topk, prototype, embed_dim)
    selected_feats = selected_feats * valid.unsqueeze(-1).to(selected_feats.dtype)

    k_tensor = selected_feats.permute(1, 0, 2).reshape(prototype * topk, embed_dim)

    orig_indices = topk_indices.permute(1, 0).reshape(prototype * topk)
    orig_indices = orig_indices.masked_fill(
      ~valid.permute(1, 0).reshape(prototype * topk), -1
    )
    return k_tensor, orig_indices

  def _scatter_attention_pair(
    self,
    attn_k: torch.Tensor,
    orig_indices: torch.LongTensor,
    num_patches: int,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    valid = orig_indices.ge(0)
    attention_logits = attn_k.new_full((num_patches + 1,), ATTENTION_FILL_VALUE)
    scatter_idx = torch.where(valid, orig_indices, num_patches)
    attention_logits.scatter_(0, scatter_idx, attn_k)
    attention_logits = attention_logits[:num_patches]

    attention_weights = attn_k.new_zeros(num_patches + 1)
    if valid.any():
      valid_probs = F.softmax(attn_k[valid], dim=0).to(dtype=attention_weights.dtype)
      attention_weights.scatter_(0, orig_indices[valid], valid_probs)
    attention_weights = attention_weights[:num_patches]
    return attention_logits, attention_weights

  def forward(self, x: List[torch.Tensor]):
    batch_embeddings = []
    batch_attention_weights = []
    batch_attention_logits = []
    for bag in x:
      bag_embedding, attention_weights, attention_logits = self._forward_single_bag(bag)
      batch_embeddings.append(bag_embedding)
      batch_attention_weights.append(attention_weights)
      batch_attention_logits.append(attention_logits)
    return (
      torch.stack(batch_embeddings),
      batch_attention_weights,
      batch_attention_logits,
    )

  def _forward_single_bag(
    self,
    x: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.view(-1, self.input_dim)
    num_patches = x.shape[0]
    patch_feats = self.patch_embed(x)

    k_tensor, orig_indices = self._build_k_tensor(patch_feats)
    k_len = k_tensor.shape[0]
    features = k_tensor.unsqueeze(0)
    features, side = self._square_pad(features)
    features = self._add_cls_token(features)
    features, _, attn_k = self._apply_trans_layers(features, side, k_len)

    attention_logits, attention_weights = self._scatter_attention_pair(
      attn_k, orig_indices, num_patches
    )
    bag_embedding = self.norm(features)[0, 0]
    return bag_embedding, attention_weights, attention_logits

  def export_model(self) -> torch.nn.Module:
    return _KTransMILExport(self).eval()


class _KTransMILExport(torch.nn.Module):
  """Single-bag KTransMIL export with ONNX-safe atten_weight MLP."""

  def __init__(self, source: KTransMIL):
    super().__init__()
    self.ktransmil = source
    self.atten_weight = source.atten_weight.export_model()
    return

  def forward(self, embedding_arr: torch.Tensor):
    neck = self.ktransmil
    x = embedding_arr.view(-1, neck.input_dim)
    num_patches = x.shape[0]
    patch_feats = neck.patch_embed(x)

    k_tensor, orig_indices = neck._build_k_tensor(patch_feats, self.atten_weight)
    k_len = k_tensor.shape[0]
    features = k_tensor.unsqueeze(0)
    features, side = neck._square_pad(features)
    features = neck._add_cls_token(features)
    features, _, attn_k = neck._apply_trans_layers(features, side, k_len)

    attention_logits, attention_weights = neck._scatter_attention_pair(
      attn_k, orig_indices, num_patches
    )
    bag_embedding = neck.norm(features)[0, 0]
    return bag_embedding, attention_weights, attention_logits
