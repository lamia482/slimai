import torch
from mmengine.config import ConfigDict

from slimai.helper.features import extract as feature_extract
from slimai.models.arch.mil import HierarchicalMIL, SLIDE_ENCODER_OUTPUT_NAMES_HIERARCHICAL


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
    solver=ConfigDict(type="torch.optim.SGD", lr=0.01),
    freeze_backbone=True,
  )
  defaults.update(kwargs)
  return HierarchicalMIL(**defaults)


def test_hierarchical_export_artifacts_rejects_identity(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  arch = _build_arch(backbone=dict(type="torch.nn.Identity"))
  try:
    arch.export_artifacts()
    raised = False
  except ValueError:
    raised = True
  assert raised


def test_hierarchical_export_patch_and_slide_forward(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  arch = _build_arch()
  artifacts = arch.export_artifacts()
  patch_encoder = artifacts["patch_encoder"]
  slide_encoder = artifacts["slide_encoder"]
  patches = torch.randn(5, 3, 8, 8)
  embedding = patch_encoder(patches)
  outputs = slide_encoder(embedding)
  names = SLIDE_ENCODER_OUTPUT_NAMES_HIERARCHICAL
  assert embedding.shape == (5, 32)
  assert len(outputs) == len(names) == 14
  marginal_idx = names.index("marginal_logits")
  conditional_idx = names.index("conditional_logits")
  assert outputs[marginal_idx].shape == (2,)
  assert outputs[conditional_idx].shape == (2,)


def test_hierarchical_export_with_transmil_neck(monkeypatch):
  monkeypatch.setitem(feature_extract.PATCH_ENCODER_BUILDERS, "UNI", _fake_uni_builder)
  arch = _build_arch(
    neck=dict(
      type="TransMIL",
      input_dim=32,
      embed_dim=32,
      num_attention_layers=2,
      num_heads=4,
      dropout=0.0,
      attention_backend="nystrom",
      export_attention_backend="nystrom",
    ),
    primary_head=dict(type="MLP", input_dim=32, output_dim=3, n_layer=2, dropout=0.0),
    marginal_head=dict(type="MLP", input_dim=32, output_dim=2, n_layer=2, dropout=0.0),
    secondary_heads=dict(
      h0=dict(type="MLP", input_dim=32, output_dim=2, n_layer=2, dropout=0.0),
    ),
  )
  artifacts = arch.export_artifacts()
  slide_encoder = artifacts["slide_encoder"]
  embedding = torch.randn(16, 32)
  outputs = slide_encoder(embedding)
  names = SLIDE_ENCODER_OUTPUT_NAMES_HIERARCHICAL
  assert len(outputs) == len(names) == 14
  assert outputs[names.index("bag_embedding")].shape == (32,)
  assert outputs[names.index("attention_weights")].shape == (16,)
  assert outputs[names.index("attention_logits")].shape == (16,)
