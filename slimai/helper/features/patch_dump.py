"""Optional raw-patch dump during WSI feature extraction.

Saves ReadRoi BGR uint8 patches (no encoder transform) into out_dir/patch/
mirroring embeddings/ hierarchy.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import h5py
import numpy as np

from sdk.reader import get_reader_by_file

SCHEMA_VERSION = "slimai_patch_dump_v1"
VALID_STRATEGIES = ("none", "all", "random_k", "first_k", "stride_k")
VALID_COMPRESSIONS = ("none", "gzip", "lzf")


def normalize_strategy(strategy: str) -> str:
  value = str(strategy or "none").strip().lower()
  if value not in VALID_STRATEGIES:
    raise ValueError(f"Unsupported save_patch_strategy={strategy!r}. Available: {list(VALID_STRATEGIES)}")
  return value


def normalize_compression(compression: str) -> Optional[str]:
  value = str(compression or "none").strip().lower()
  if value not in VALID_COMPRESSIONS:
    raise ValueError(
      f"Unsupported save_patch_compression={compression!r}. Available: {list(VALID_COMPRESSIONS)}"
    )
  if value == "none":
    return None
  return value


def select_patch_indices(
  n: int,
  *,
  strategy: str,
  k: int = 64,
  seed: int = 0,
) -> np.ndarray:
  """Return int32 indices into full region_np for the dump strategy."""
  strategy_name = normalize_strategy(strategy)
  n = int(n)
  if n <= 0 or strategy_name == "none":
    return np.zeros((0,), dtype=np.int32)

  if strategy_name == "all":
    return np.arange(n, dtype=np.int32)

  if strategy_name == "first_k":
    take = max(0, min(int(k), n))
    return np.arange(take, dtype=np.int32)

  if strategy_name == "stride_k":
    step = max(1, int(k))
    return np.arange(0, n, step, dtype=np.int32)

  if strategy_name == "random_k":
    take = max(0, min(int(k), n))
    if take <= 0:
      return np.zeros((0,), dtype=np.int32)
    if take >= n:
      return np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(n, size=take, replace=False)
    chosen.sort()
    return chosen.astype(np.int32)

  raise ValueError(f"Unhandled strategy: {strategy_name}")


def resolve_patch_h5_path(
  *,
  out_dir: Path,
  wsi_file: str,
  relative_path: str,
  embedding_tag: str,
  preserve_structure: bool,
) -> Path:
  file_name = f"{Path(wsi_file).stem}.wsi_patch_{embedding_tag}.h5"
  if not preserve_structure:
    return out_dir / file_name
  rel_parent = Path(relative_path).parent
  return out_dir / "patch" / rel_parent / file_name


def should_skip_existing_patch(
  path: Path,
  *,
  skip_existing: bool,
  strategy: str,
  k: int,
  seed: int,
) -> bool:
  if not skip_existing or not path.is_file():
    return False
  try:
    with h5py.File(path.as_posix(), "r") as fp:
      if str(fp.attrs.get("schema_version", "")) != SCHEMA_VERSION:
        return False
      if str(fp.attrs.get("save_patch_strategy", "")) != normalize_strategy(strategy):
        return False
      if normalize_strategy(strategy) in {"random_k", "first_k", "stride_k"}:
        if int(fp.attrs.get("save_patch_k", -1)) != int(k):
          return False
      if normalize_strategy(strategy) == "random_k":
        if int(fp.attrs.get("save_patch_seed", -1)) != int(seed):
          return False
      if "image_np" not in fp or "region_np" not in fp or "patch_index" not in fp:
        return False
      if int(fp["image_np"].shape[0]) != int(fp["region_np"].shape[0]):
        return False
      if int(fp["image_np"].shape[0]) != int(fp["patch_index"].shape[0]):
        return False
  except Exception:
    return False
  return True


def _parse_region_row(region: np.ndarray, patch_size: int, default_mag: float) -> tuple:
  region = np.asarray(region).reshape(-1)
  if region.size == 2:
    x, y = float(region[0]), float(region[1])
    return x, y, float(patch_size), float(patch_size), float(default_mag)
  if region.size == 4:
    x, y, w, h = [float(v) for v in region.tolist()]
    return x, y, w, h, float(default_mag)
  if region.size == 5:
    x, y, w, h, mag = [float(v) for v in region.tolist()]
    return x, y, w, h, mag
  raise ValueError(f"Invalid region row shape: {region.shape}")


def dump_patches_to_h5(
  *,
  wsi_file: str,
  relative_path: str,
  full_region_np: np.ndarray,
  indices: np.ndarray,
  out_path: Path,
  runtime_params: Dict[str, object],
  read_scale: float,
  patch_size: int,
  strategy: str,
  k: int,
  seed: int,
  compression: str = "none",
  wsi_md5: str = "",
) -> Dict[str, object]:
  """Read selected ROIs as BGR uint8 and atomically write patch h5."""
  strategy_name = normalize_strategy(strategy)
  if strategy_name == "none":
    return {"status": "skipped_none", "selected_count": 0}

  full = np.asarray(full_region_np, dtype=np.float32)
  if full.ndim != 2 or full.shape[0] == 0:
    return {"status": "skipped_empty_region", "selected_count": 0}

  idx = np.asarray(indices, dtype=np.int32).reshape(-1)
  if idx.size == 0:
    return {"status": "skipped_empty_selection", "selected_count": 0}
  if np.any(idx < 0) or np.any(idx >= full.shape[0]):
    raise ValueError("patch indices out of range for full_region_np")

  selected_region = full[idx]
  h5_compression = normalize_compression(compression)

  reader = get_reader_by_file(wsi_file, scale=float(read_scale))
  if not getattr(reader, "status", False):
    raise ValueError(f"Failed to open WSI for patch dump: {wsi_file}")

  images = []
  for row in selected_region:
    x, y, w, h, mag = _parse_region_row(row, patch_size=patch_size, default_mag=float(read_scale))
    patch = reader.ReadRoi(x, y, w, h, scale=mag)
    if patch is None:
      raise ValueError(f"ReadRoi returned None at x={x} y={y} w={w} h={h} mag={mag} wsi={wsi_file}")
    arr = np.asarray(patch)
    if arr.ndim != 3 or arr.shape[2] != 3:
      raise ValueError(f"Unexpected patch shape from ReadRoi: {arr.shape}")
    images.append(arr.astype(np.uint8, copy=False))

  # Stack; allow ragged via resize check
  shapes = {im.shape for im in images}
  if len(shapes) != 1:
    # Pad/crop not expected for fixed patch_size pipelines; fail clearly.
    raise ValueError(f"Inhomogeneous patch shapes in dump: {sorted(shapes)}")
  image_np = np.stack(images, axis=0)

  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
  string_dtype = h5py.string_dtype(encoding="utf-8")

  ds_kwargs = {}
  if h5_compression is not None:
    ds_kwargs["compression"] = h5_compression

  with h5py.File(tmp_path.as_posix(), "w") as fp:
    fp.attrs["schema_version"] = SCHEMA_VERSION
    fp.attrs["wsi_file"] = str(wsi_file)
    fp.attrs["relative_path"] = str(relative_path)
    fp.attrs["wsi_md5"] = str(wsi_md5 or "")
    fp.attrs["embedding_tag"] = runtime_params.get("embedding_tag", "")
    fp.attrs["read_scale"] = float(runtime_params.get("read_scale", read_scale))
    fp.attrs["operate_scale"] = float(runtime_params.get("operate_scale", 1.25))
    fp.attrs["patch_size"] = int(runtime_params.get("patch_size", patch_size))
    fp.attrs["stride_size"] = int(runtime_params.get("stride_size", patch_size))
    fp.attrs["to_gray"] = bool(runtime_params.get("to_gray", False))
    fp.attrs["min_tissue_ratio"] = float(runtime_params.get("min_tissue_ratio", 0.05))
    fp.attrs["tissue_shrink"] = str(runtime_params.get("tissue_shrink", "tissue"))
    encoder_list = list(runtime_params.get("encoder_list", []) or [])
    fp.attrs.create("encoder_list", np.asarray(encoder_list, dtype=object), dtype=string_dtype)
    fp.attrs.create("patch_encoder_list", np.asarray(encoder_list, dtype=object), dtype=string_dtype)
    fp.attrs["save_patch_strategy"] = strategy_name
    fp.attrs["save_patch_k"] = int(k)
    fp.attrs["save_patch_seed"] = int(seed)
    fp.attrs["save_patch_compression"] = str(compression or "none")
    fp.attrs["selected_count"] = int(idx.size)
    fp.attrs["full_patch_count"] = int(full.shape[0])

    fp.create_dataset("image_np", data=image_np, dtype=np.uint8, **ds_kwargs)
    fp.create_dataset("region_np", data=selected_region.astype(np.float32), dtype=np.float32)
    fp.create_dataset("patch_index", data=idx.astype(np.int32), dtype=np.int32)

  os.replace(tmp_path.as_posix(), out_path.as_posix())
  return {
    "status": "dumped",
    "selected_count": int(idx.size),
    "full_patch_count": int(full.shape[0]),
    "path": out_path.as_posix(),
  }


def maybe_dump_patches_for_item(
  *,
  config_strategy: str,
  config_k: int,
  config_seed: int,
  config_compression: str,
  skip_existing_patch: bool,
  out_dir: Path,
  wsi_file: str,
  relative_path: str,
  embedding_tag: str,
  preserve_structure: bool,
  full_region_np: np.ndarray,
  runtime_params: Dict[str, object],
  read_scale: float,
  patch_size: int,
  wsi_md5: str = "",
) -> Dict[str, object]:
  strategy_name = normalize_strategy(config_strategy)
  if strategy_name == "none":
    return {"status": "skipped_none", "selected_count": 0}

  out_path = resolve_patch_h5_path(
    out_dir=out_dir,
    wsi_file=wsi_file,
    relative_path=relative_path,
    embedding_tag=embedding_tag,
    preserve_structure=preserve_structure,
  )
  if should_skip_existing_patch(
    out_path,
    skip_existing=skip_existing_patch,
    strategy=strategy_name,
    k=config_k,
    seed=config_seed,
  ):
    return {
      "status": "skipped_existing",
      "selected_count": 0,
      "path": out_path.as_posix(),
    }

  indices = select_patch_indices(
    int(np.asarray(full_region_np).shape[0]),
    strategy=strategy_name,
    k=config_k,
    seed=config_seed,
  )
  return dump_patches_to_h5(
    wsi_file=wsi_file,
    relative_path=relative_path,
    full_region_np=full_region_np,
    indices=indices,
    out_path=out_path,
    runtime_params=runtime_params,
    read_scale=read_scale,
    patch_size=patch_size,
    strategy=strategy_name,
    k=config_k,
    seed=config_seed,
    compression=config_compression,
    wsi_md5=wsi_md5,
  )
