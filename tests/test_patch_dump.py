"""Unit tests for optional patch dump during feature extraction."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest

from slimai.helper.features import patch_dump


def test_select_patch_indices_none_and_all():
  assert patch_dump.select_patch_indices(10, strategy="none").tolist() == []
  assert patch_dump.select_patch_indices(5, strategy="all").tolist() == [0, 1, 2, 3, 4]
  assert patch_dump.select_patch_indices(0, strategy="all").tolist() == []


def test_select_patch_indices_first_k_and_stride_k():
  assert patch_dump.select_patch_indices(10, strategy="first_k", k=3).tolist() == [0, 1, 2]
  assert patch_dump.select_patch_indices(5, strategy="first_k", k=99).tolist() == [0, 1, 2, 3, 4]
  assert patch_dump.select_patch_indices(10, strategy="stride_k", k=3).tolist() == [0, 3, 6, 9]
  assert patch_dump.select_patch_indices(4, strategy="stride_k", k=0).tolist() == [0, 1, 2, 3]


def test_select_patch_indices_random_k_deterministic():
  a = patch_dump.select_patch_indices(20, strategy="random_k", k=5, seed=7)
  b = patch_dump.select_patch_indices(20, strategy="random_k", k=5, seed=7)
  c = patch_dump.select_patch_indices(20, strategy="random_k", k=5, seed=8)
  assert a.tolist() == b.tolist()
  assert a.tolist() != c.tolist()
  assert len(a) == 5
  assert list(a) == sorted(a.tolist())
  assert patch_dump.select_patch_indices(3, strategy="random_k", k=10, seed=0).tolist() == [0, 1, 2]


def test_select_patch_indices_invalid_strategy():
  with pytest.raises(ValueError):
    patch_dump.select_patch_indices(3, strategy="weird")


def test_resolve_patch_h5_path_mirrors_embeddings():
  out_dir = Path("/tmp/out")
  flat = patch_dump.resolve_patch_h5_path(
    out_dir=out_dir,
    wsi_file="/data/a.wsi",
    relative_path="a.wsi",
    embedding_tag="embedding",
    preserve_structure=False,
  )
  assert flat == out_dir / "a.wsi_patch_embedding.h5"

  nested = patch_dump.resolve_patch_h5_path(
    out_dir=out_dir,
    wsi_file="/data/冰冻/2024/2/XXX.wsi",
    relative_path="冰冻/2024/2/XXX.wsi",
    embedding_tag="embedding",
    preserve_structure=True,
  )
  assert nested == out_dir / "patch" / "冰冻" / "2024" / "2" / "XXX.wsi_patch_embedding.h5"


class _FakeReader:
  status = True

  def ReadRoi(self, x, y, w, h, scale=None):
    # Distinct BGR pattern: B=x%256, G=y%256, R=mag-ish
    mag = int(scale or 0)
    patch = np.zeros((int(h), int(w), 3), dtype=np.uint8)
    patch[..., 0] = int(x) % 256
    patch[..., 1] = int(y) % 256
    patch[..., 2] = mag % 256
    return patch


def test_dump_patches_to_h5_schema_bgr(tmp_path):
  full_region = np.asarray(
    [
      [10, 20, 8, 8, 20],
      [30, 40, 8, 8, 20],
      [50, 60, 8, 8, 20],
      [70, 80, 8, 8, 20],
    ],
    dtype=np.float32,
  )
  indices = np.asarray([0, 2], dtype=np.int32)
  out_path = tmp_path / "patch" / "sample.wsi_patch_embedding.h5"
  runtime = {
    "embedding_tag": "embedding",
    "encoder_list": ["UNI"],
    "read_scale": 20.0,
    "operate_scale": 1.25,
    "patch_size": 8,
    "stride_size": 8,
    "to_gray": False,
    "min_tissue_ratio": 0.05,
    "tissue_shrink": "tissue",
  }

  with mock.patch.object(patch_dump, "get_reader_by_file", return_value=_FakeReader()):
    result = patch_dump.dump_patches_to_h5(
      wsi_file="/fake/sample.wsi",
      relative_path="冰冻/sample.wsi",
      full_region_np=full_region,
      indices=indices,
      out_path=out_path,
      runtime_params=runtime,
      read_scale=20.0,
      patch_size=8,
      strategy="first_k",
      k=2,
      seed=0,
      compression="none",
      wsi_md5="abc",
    )

  assert result["status"] == "dumped"
  assert out_path.is_file()
  with h5py.File(out_path.as_posix(), "r") as fp:
    assert str(fp.attrs["schema_version"]) == patch_dump.SCHEMA_VERSION
    assert str(fp.attrs["save_patch_strategy"]) == "first_k"
    assert int(fp.attrs["selected_count"]) == 2
    assert int(fp.attrs["full_patch_count"]) == 4
    image_np = fp["image_np"][:]
    region_np = fp["region_np"][:]
    patch_index = fp["patch_index"][:]
    assert image_np.dtype == np.uint8
    assert image_np.shape == (2, 8, 8, 3)
    # BGR: channel0=B=x, channel1=G=y
    assert int(image_np[0, 0, 0, 0]) == 10
    assert int(image_np[0, 0, 0, 1]) == 20
    assert int(image_np[1, 0, 0, 0]) == 50
    assert int(image_np[1, 0, 0, 1]) == 60
    np.testing.assert_allclose(region_np, full_region[indices])
    np.testing.assert_array_equal(patch_index, indices)


def test_should_skip_existing_patch_compatible(tmp_path):
  path = tmp_path / "a.h5"
  with h5py.File(path.as_posix(), "w") as fp:
    fp.attrs["schema_version"] = patch_dump.SCHEMA_VERSION
    fp.attrs["save_patch_strategy"] = "random_k"
    fp.attrs["save_patch_k"] = 2
    fp.attrs["save_patch_seed"] = 1
    fp.create_dataset("image_np", data=np.zeros((2, 4, 4, 3), dtype=np.uint8))
    fp.create_dataset("region_np", data=np.zeros((2, 5), dtype=np.float32))
    fp.create_dataset("patch_index", data=np.asarray([0, 1], dtype=np.int32))

  assert patch_dump.should_skip_existing_patch(
    path, skip_existing=True, strategy="random_k", k=2, seed=1
  )
  assert not patch_dump.should_skip_existing_patch(
    path, skip_existing=True, strategy="random_k", k=3, seed=1
  )
  assert not patch_dump.should_skip_existing_patch(
    path, skip_existing=False, strategy="random_k", k=2, seed=1
  )


def test_maybe_dump_skips_none(tmp_path):
  result = patch_dump.maybe_dump_patches_for_item(
    config_strategy="none",
    config_k=64,
    config_seed=0,
    config_compression="none",
    skip_existing_patch=True,
    out_dir=tmp_path,
    wsi_file="/x.wsi",
    relative_path="x.wsi",
    embedding_tag="embedding",
    preserve_structure=True,
    full_region_np=np.zeros((3, 5), dtype=np.float32),
    runtime_params={"embedding_tag": "embedding", "encoder_list": ["UNI"]},
    read_scale=20.0,
    patch_size=224,
  )
  assert result["status"] == "skipped_none"
