import pytest
import torch

from slimai.models.component.transmil import KTransMIL, TransMIL, _KTransMILExport


def _make_ktransmil(**kwargs):
  defaults = dict(
    input_dim=32,
    embed_dim=32,
    num_attention_layers=2,
    num_heads=4,
    dropout=0.0,
    prototype=8,
    topk=4,
  )
  defaults.update(kwargs)
  return KTransMIL(**defaults)


def test_ktransmil_rejects_dotproduct_export():
  with pytest.raises(ValueError, match="dotproduct"):
    KTransMIL(
      input_dim=32,
      embed_dim=32,
      num_heads=4,
      export_attention_backend="dotproduct",
    )
  with pytest.raises(ValueError, match="nystrom"):
    KTransMIL(
      input_dim=32,
      embed_dim=32,
      num_heads=4,
      attention_backend="dotproduct",
      export_attention_backend="nystrom",
    )


def test_ktransmil_scatter_attention_bfloat16():
  neck = _make_ktransmil()
  neck.eval()
  attn_k = torch.randn(32, dtype=torch.bfloat16)
  orig_indices = torch.tensor(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    dtype=torch.long,
  )
  logits, weights = neck._scatter_attention_pair(attn_k, orig_indices, num_patches=20)
  assert logits.dtype == torch.bfloat16
  assert weights.dtype == torch.bfloat16
  selected = torch.isfinite(logits)
  assert torch.allclose(weights[selected].sum(), torch.tensor(1.0, dtype=torch.bfloat16), atol=1e-2)
  assert torch.all(weights[~selected] == 0)


def test_ktransmil_scatter_attention_shape():
  neck = _make_ktransmil()
  neck.eval()
  x = torch.randn(20, 32)
  bag, attn, attn_logits = neck([x])
  assert bag.shape == (1, 32)
  assert attn[0].shape == (20,)
  assert attn_logits[0].shape == (20,)
  selected = torch.isfinite(attn_logits[0])
  assert selected.sum() <= 8 * 4
  assert selected.sum() > 0
  assert torch.allclose(attn[0].sum(), torch.tensor(1.0), atol=1e-5)
  assert torch.all(attn[0][~selected] == 0)


def test_ktransmil_default_k_tensor_length():
  neck = KTransMIL(
    input_dim=32,
    embed_dim=32,
    num_attention_layers=2,
    num_heads=4,
    dropout=0.0,
    prototype=32,
    topk=32,
  )
  neck.eval()
  x = torch.randn(200, 32)
  _, attn, _ = neck([x])
  assert attn[0].shape == (200,)
  k_tensor, _ = neck._build_k_tensor(neck.patch_embed(x))
  assert k_tensor.shape == (32 * 32, 32)


def _build_k_tensor_gather_reference(patch_feats, subclass, prototype, topk):
  """Legacy expand/gather path kept for regression checks."""
  _, embed_dim = patch_feats.shape
  device = patch_feats.device
  labels = subclass.argmax(dim=1)
  class_mask = labels.unsqueeze(1).eq(
    torch.arange(prototype, device=device, dtype=labels.dtype)
  )
  masked_scores = subclass.masked_fill(~class_mask, float("-inf"))
  inf_pad = masked_scores.new_full((topk, prototype), float("-inf"))
  padded_scores = torch.cat([masked_scores, inf_pad], dim=0)
  topk_scores, topk_indices = padded_scores.topk(topk, dim=0)
  valid = topk_scores.isfinite() & topk_scores.gt(float("-inf"))
  valid = valid & topk_indices.lt(masked_scores.size(0))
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


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
def test_ktransmil_npu_topk_cpu_fallback_matches_2d_topk():
  neck = _make_ktransmil(prototype=8, topk=4)
  num_patches = 200
  subclass = torch.randn(num_patches, neck.prototype)
  labels = subclass.argmax(dim=1)
  class_mask = labels.unsqueeze(1).eq(
    torch.arange(neck.prototype, dtype=labels.dtype)
  )
  masked_scores = subclass.masked_fill(~class_mask, float("-inf"))
  masked_npu = masked_scores.to("npu")
  with torch.inference_mode():
    npu_scores, npu_indices = neck._topk_per_prototype_columns(masked_npu, neck.topk)
    inf_pad = masked_scores.new_full((neck.topk, neck.prototype), float("-inf"))
    padded_scores = torch.cat([masked_scores, inf_pad], dim=0)
    ref_scores, ref_indices = padded_scores.topk(neck.topk, dim=0)
    ref_valid = ref_indices.lt(masked_scores.size(0))
    ref_scores = ref_scores.masked_fill(~ref_valid, float("-inf"))
  assert torch.equal(npu_indices.cpu(), ref_indices)
  assert torch.allclose(npu_scores.cpu(), ref_scores)


def test_ktransmil_column_topk_matches_2d_topk():
  neck = _make_ktransmil(prototype=8, topk=4)
  num_patches = 200
  subclass = torch.randn(num_patches, neck.prototype)
  labels = subclass.argmax(dim=1)
  class_mask = labels.unsqueeze(1).eq(
    torch.arange(neck.prototype, dtype=labels.dtype)
  )
  masked_scores = subclass.masked_fill(~class_mask, float("-inf"))
  col_scores, col_indices = neck._topk_per_prototype_columns(masked_scores, neck.topk)
  inf_pad = masked_scores.new_full((neck.topk, neck.prototype), float("-inf"))
  padded_scores = torch.cat([masked_scores, inf_pad], dim=0)
  ref_scores, ref_indices = padded_scores.topk(neck.topk, dim=0)
  ref_valid = ref_indices.lt(masked_scores.size(0))
  ref_scores = ref_scores.masked_fill(~ref_valid, float("-inf"))
  assert torch.equal(col_indices, ref_indices)
  assert torch.allclose(col_scores, ref_scores)


def test_ktransmil_build_k_tensor_export_trace_patches():
  """Match exporter slide trace dummy: 16 patches with topk=32."""
  neck = _make_ktransmil(prototype=32, topk=32)
  neck.eval()
  patch_feats = torch.randn(16, 32)
  with torch.inference_mode():
    k_tensor, orig_indices = neck._build_k_tensor(patch_feats)
    subclass = neck._run_atten_mlp(patch_feats, neck.atten_weight)
    k_ref, orig_ref = _build_k_tensor_gather_reference(
      patch_feats, subclass, neck.prototype, neck.topk
    )
  assert k_tensor.shape == (32 * 32, 32)
  assert torch.allclose(k_tensor, k_ref)
  assert torch.equal(orig_indices, orig_ref)


def test_ktransmil_build_k_tensor_small_bag():
  neck = _make_ktransmil(prototype=8, topk=4)
  neck.eval()
  patch_feats = torch.randn(2, 32)
  with torch.inference_mode():
    k_tensor, orig_indices = neck._build_k_tensor(patch_feats)
    subclass = neck._run_atten_mlp(patch_feats, neck.atten_weight)
    k_ref, orig_ref = _build_k_tensor_gather_reference(
      patch_feats, subclass, neck.prototype, neck.topk
    )
  assert k_tensor.shape == (neck.prototype * neck.topk, 32)
  assert torch.allclose(k_tensor, k_ref)
  assert torch.equal(orig_indices, orig_ref)


def test_ktransmil_build_k_tensor_matches_gather_reference():
  neck = _make_ktransmil(prototype=8, topk=4)
  neck.eval()
  patch_feats = torch.randn(512, 32)
  with torch.inference_mode():
    subclass = neck._run_atten_mlp(patch_feats, neck.atten_weight)
    k_new, orig_new = neck._build_k_tensor(patch_feats)
    k_ref, orig_ref = _build_k_tensor_gather_reference(
      patch_feats, subclass, neck.prototype, neck.topk
    )
  assert torch.allclose(k_new, k_ref)
  assert torch.equal(orig_new, orig_ref)


def test_ktransmil_chunked_atten_mlp_matches_full_forward():
  neck = _make_ktransmil(prototype=8, topk=4, atten_mlp_chunk_size=64)
  neck.eval()
  patch_feats = torch.randn(200, 32)
  with torch.inference_mode():
    full_out = neck.atten_weight(patch_feats)
    chunk_out = neck._run_atten_mlp(patch_feats, neck.atten_weight)
  assert torch.allclose(full_out, chunk_out)


def test_ktransmil_inherits_transmil():
  neck = _make_ktransmil()
  assert isinstance(neck, TransMIL)
  assert hasattr(neck, "blocks")
  assert hasattr(neck, "atten_weight")


def test_ktransmil_export_matches_forward():
  neck = _make_ktransmil().eval()
  x = torch.randn(20, 32)
  export_mod = neck.export_model()
  bag_a, attn_a, logits_a = export_mod(x)
  bag_b, attn_b, logits_b = neck([x])
  assert torch.allclose(bag_a, bag_b[0], atol=1e-5)
  assert torch.allclose(attn_a, attn_b[0], atol=1e-5)
  assert torch.allclose(logits_a, logits_b[0], atol=1e-5)
  assert isinstance(export_mod, _KTransMILExport)
  assert export_mod.ktransmil.attention_backend == "nystrom"
  assert export_mod.ktransmil.export_attention_backend == "nystrom"
