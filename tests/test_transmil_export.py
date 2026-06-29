import pytest
import torch
import torch.nn.functional as F

from slimai.models.component.transmil import TransMIL


def test_transmil_rejects_dotproduct():
  with pytest.raises(ValueError, match="nystrom"):
    TransMIL(
      input_dim=32,
      embed_dim=32,
      num_heads=4,
      attention_backend="dotproduct",
    )
  with pytest.raises(ValueError, match="nystrom"):
    TransMIL(
      input_dim=32,
      embed_dim=32,
      num_heads=4,
      export_attention_backend="dotproduct",
    )


def test_transmil_nystrom_export_matches_single_bag_forward():
  transmil = TransMIL(
    input_dim=32,
    embed_dim=32,
    num_attention_layers=2,
    num_heads=4,
    dropout=0.0,
    attention_backend="nystrom",
    export_attention_backend="nystrom",
  )
  transmil.eval()
  embedding = torch.randn(10, 32)
  export_module = transmil.export_model()
  bag_export, attn_export, logits_export = export_module(embedding)
  bag_train, attn_train, logits_train = transmil([embedding])
  assert export_module.transmil.attention_backend == "nystrom"
  assert torch.allclose(bag_export, bag_train[0], atol=1e-5)
  assert torch.allclose(attn_export, attn_train[0], atol=1e-5)
  assert torch.allclose(logits_export, logits_train[0], atol=1e-5)
  assert torch.allclose(attn_export, F.softmax(logits_export, dim=-1), atol=1e-5)


def test_transmil_nystrom_export_is_self_consistent():
  transmil = TransMIL(
    input_dim=32,
    embed_dim=32,
    num_attention_layers=2,
    num_heads=4,
    dropout=0.0,
    attention_backend="nystrom",
    export_attention_backend="nystrom",
  )
  transmil.eval()
  embedding = torch.randn(10, 32)
  export_module = transmil.export_model()
  bag_a, attn_a, logits_a = export_module(embedding)
  bag_b, attn_b, logits_b = export_module(embedding)
  assert torch.allclose(bag_a, bag_b, atol=1e-5)
  assert torch.allclose(attn_a, attn_b, atol=1e-5)
  assert torch.allclose(logits_a, logits_b, atol=1e-5)
