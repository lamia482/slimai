import torch
from mmengine.config import ConfigDict

from slimai.helper.features import extract as feature_extract
from slimai.models.arch.mil import (
  HierarchicalMIL,
  SLIDE_ENCODER_EXPLAIN_OUTPUT_NAMES,
)


def _fake_uni_builder(cache_dir: str):
  del cache_dir
  encoder = torch.nn.Sequential(
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(3, 32),
  )
  encoder.eval()
  return encoder, (lambda tensor: tensor), 32


def _build_arch(**kwargs):
  defaults = dict(
    backbone=dict(type="PatchEncoderBackbone", encoder_name="UNI", cache_dir="/tmp"),
    neck=dict(type="ABMIL", input_dim=32, hidden_dim=16, attention="gated", dropout=0.0),
    primary_head=dict(type="MLP", input_dim=32, output_dim=3, n_layer=2, dropout=0.0),
    marginal_head=dict(type="MLP", input_dim=32, output_dim=2, n_layer=2, dropout=0.0),
    secondary_heads=dict(
      h0=dict(type="MLP", input_dim=32, output_dim=2, n_layer=2, dropout=0.0),
    ),
    primary_head_keys=["h0"],
    secondary_global_parent_idx=[0, 0],
    secondary_global_local_idx=[0, 1],
    ih_abmil_explain=dict(enable=True, export_explain_onnx=True),
    solver=ConfigDict(type="torch.optim.SGD", lr=0.01),
    freeze_backbone=True,
  )
  defaults.update(kwargs)
  return HierarchicalMIL(**defaults)


def test_hierarchical_explain_export_forward(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  arch = _build_arch()
  artifacts = arch.export_artifacts()
  assert "slide_encoder_explain" in artifacts
  explain = artifacts["slide_encoder_explain"]
  embedding = torch.randn(16, 32)
  outputs = explain(embedding)
  assert len(outputs) == len(SLIDE_ENCODER_EXPLAIN_OUTPUT_NAMES)
  assert outputs[1].shape == (16, 3)
  assert outputs[3].shape == (16, 2)


def test_patch_path_postprocess(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  arch = _build_arch()
  emb = torch.randn(8, 32)
  atten = torch.softmax(torch.randn(8), dim=0)
  out = arch._compute_patch_path_for_sample(emb, atten)
  assert out["patch_primary_softmax"].shape == (8, 3)
  assert out["patch_conditional_softmax"].shape == (8, 2)
  assert out["slide_primary_from_patches"].shape == (3,)


def test_clam_mb4_explain_export_forward(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  fuse_dim = 12
  arch = _build_arch(
    neck=dict(
      type="CLAMMB4",
      input_dim=32,
      hidden_dim=16,
      num_primary_branches=3,
      attention="gated",
      dropout=0.0,
    ),
    primary_head=dict(type="MLP", input_dim=fuse_dim, output_dim=3, n_layer=2, dropout=0.0),
    marginal_head=dict(type="MLP", input_dim=fuse_dim, output_dim=2, n_layer=2, dropout=0.0),
    secondary_heads=dict(
      h0=dict(type="MLP", input_dim=16, output_dim=2, n_layer=2, dropout=0.0),
    ),
    primary_head_keys=["h0"],
  )
  artifacts = arch.export_artifacts()
  explain = artifacts["slide_encoder_explain"]
  embedding = torch.randn(10, 32)
  outputs = explain(embedding)
  assert len(outputs) == len(SLIDE_ENCODER_EXPLAIN_OUTPUT_NAMES)
  assert outputs[0].shape == (10, 3)
  assert outputs[1].shape == (10, 3)
  assert outputs[3].shape == (10, 2)

  patch_out = arch._compute_patch_path_for_sample(embedding, outputs[0])
  assert patch_out["patch_primary_softmax"].shape == (10, 3)
  assert patch_out["patch_conditional_softmax"].shape == (10, 2)
