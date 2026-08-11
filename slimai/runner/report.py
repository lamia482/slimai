import ast
import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mmengine
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
  accuracy_score,
  auc,
  average_precision_score,
  cohen_kappa_score,
  confusion_matrix,
  f1_score,
  precision_recall_curve,
  roc_auc_score,
  roc_curve,
)
from sklearn.preprocessing import label_binarize

from slimai.helper.help_utils import print_log
from .sample_analysis_export import write_sample_analysis_bundle


class ExperimentReporter(object):
  def __init__(
    self,
    *,
    work_dir: Path,
    cfg,
    train_dataloader=None,
    valid_dataloader=None,
    test_dataloader=None,
    external_test_dataloaders=None,
    model_desc: Optional[str] = None,
  ):
    self.work_dir = Path(work_dir).resolve()
    self.results_dir = self.work_dir / "results"
    self.results_dir.mkdir(parents=True, exist_ok=True)
    self.cfg = cfg
    self.model_desc = model_desc or ""
    self.signature = str(self.cfg.get("signature", "N/A"))
    self.chart_counter = 0
    self.dataset_info = {
      "train": self._collect_dataset_info(train_dataloader),
      "valid": self._collect_dataset_info(valid_dataloader),
      "test": self._collect_dataset_info(test_dataloader),
    }
    self.external_dataset_info = self._collect_external_dataset_info(external_test_dataloaders)
    self.class_names = self._resolve_class_names()
    self.display_class_names = self._resolve_display_class_names(self.class_names)
    self.secondary_class_names = self._resolve_secondary_canonical_class_names_from_cfg()
    self.display_secondary_class_names = self._resolve_display_class_names(self.secondary_class_names)
    self.secondary_alias_to_canonical = self._resolve_secondary_alias_to_canonical_flat()
    sample_analysis_cfg = self.cfg.get("SAMPLE_ANALYSIS", {}) if isinstance(self.cfg.get("SAMPLE_ANALYSIS", {}), dict) else {}
    cfg_enable = sample_analysis_cfg.get("enable", None)
    env_enable = str(os.getenv("SLIMAI_EXPORT_SAMPLE_ANALYSIS", "1")).strip().lower()
    env_disable = env_enable in {"0", "false", "no", "off"}
    if isinstance(cfg_enable, bool):
      self.enable_sample_analysis_export = cfg_enable and (not env_disable)
    else:
      self.enable_sample_analysis_export = not env_disable
    return

  def _next_chart_id(self, prefix: str):
    self.chart_counter += 1
    return f"{prefix}_{self.chart_counter}"

  def _to_plain(self, value: Any):
    if isinstance(value, torch.Tensor):
      value = value.detach().cpu()
      if value.numel() == 1:
        return float(value.item())
      return value.tolist()
    if isinstance(value, np.ndarray):
      return value.tolist()
    if isinstance(value, (list, tuple)):
      return [self._to_plain(v) for v in value]
    if isinstance(value, dict):
      return {k: self._to_plain(v) for k, v in value.items()}
    return value

  def _format_float(self, value: float):
    return format(float(value), ".8g")

  def _format_plain(self, value: Any):
    value = self._to_plain(value)
    if isinstance(value, bool):
      return str(value)
    if isinstance(value, (np.floating, float)):
      return self._format_float(float(value))
    if isinstance(value, (np.integer, int)):
      return str(int(value))
    if isinstance(value, list):
      return [self._format_plain(v) for v in value]
    if isinstance(value, dict):
      return {k: self._format_plain(v) for k, v in value.items()}
    return value

  def _display_class_name(self, index: int, name: Optional[str] = None):
    text = str(index if name is None else name)
    prefix = f"{index} - "
    if text.startswith(prefix):
      return text
    return f"{index} - {text}"

  def _resolve_display_class_names(self, class_names: List[str]):
    if len(class_names) == 0:
      return []
    return [self._display_class_name(i, class_names[i]) for i in range(len(class_names))]

  def _is_generic_class_names(self, class_names: List[str]):
    if len(class_names) == 0:
      return True
    for i, name in enumerate(class_names):
      if str(name) != str(i):
        return False
    return True

  def _resolve_class_names_from_cfg(self, expected_num_classes: Optional[int] = None):
    loader_keys = ["VALID_LOADER", "VAL_LOADER", "TEST_LOADER", "TRAIN_LOADER"]
    for key in loader_keys:
      loader_cfg = self.cfg.get(key, None)
      if not isinstance(loader_cfg, dict):
        continue
      dataset_cfg = loader_cfg.get("dataset", None)
      if not isinstance(dataset_cfg, dict):
        continue
      label_mapping = dataset_cfg.get("label_mapping", None)
      if isinstance(label_mapping, str):
        try:
          label_mapping = ast.literal_eval(label_mapping)
        except Exception:
          label_mapping = None
      if not isinstance(label_mapping, dict) or len(label_mapping) == 0:
        continue
      inv = {}
      for name, index in label_mapping.items():
        if isinstance(index, (int, np.integer)):
          inv[int(index)] = str(name)
      if len(inv) == 0:
        continue
      max_index = max(inv.keys())
      num_classes = max_index + 1
      if isinstance(expected_num_classes, int):
        num_classes = max(num_classes, expected_num_classes)
      return [inv.get(i, str(i)) for i in range(num_classes)]
    return None

  def _resolve_secondary_canonical_class_names_from_cfg(self):
    primary_keys = self.cfg.get("PRIMARY_HEAD_KEYS", None)
    canonical_local = self.cfg.get("SECONDARY_CANONICAL_LOCAL_MAPPING", None)
    if isinstance(primary_keys, list) and isinstance(canonical_local, dict) and len(canonical_local) > 0:
      names = []
      for primary_name in primary_keys:
        local_mapping = canonical_local.get(primary_name, {})
        if not isinstance(local_mapping, dict):
          continue
        ordered = sorted(local_mapping.items(), key=lambda item: int(item[1]))
        names.extend(str(name) for name, _ in ordered)
      if len(names) > 0:
        return names

    taxonomy = self.cfg.get("LABEL_TAXONOMY", {})
    if isinstance(taxonomy, dict):
      canonical_local = taxonomy.get("secondary_canonical_local", None)
      primary_mapping = taxonomy.get("primary", None)
      if isinstance(canonical_local, dict) and isinstance(primary_mapping, dict):
        primary_keys = [
          name for name, _ in sorted(primary_mapping.items(), key=lambda kv: kv[1])
        ]
        names = []
        for primary_name in primary_keys:
          local_mapping = canonical_local.get(primary_name, {})
          if not isinstance(local_mapping, dict):
            continue
          ordered = sorted(local_mapping.items(), key=lambda item: int(item[1]))
          names.extend(str(name) for name, _ in ordered)
        if len(names) > 0:
          return names

    loader_keys = ["VALID_LOADER", "VAL_LOADER", "TEST_LOADER", "TRAIN_LOADER"]
    for key in loader_keys:
      loader_cfg = self.cfg.get(key, None)
      if not isinstance(loader_cfg, dict):
        continue
      dataset_cfg = loader_cfg.get("dataset", None)
      if not isinstance(dataset_cfg, dict):
        continue
      label_mapping = dataset_cfg.get("secondary_label_mapping", None)
      if isinstance(label_mapping, str):
        try:
          label_mapping = ast.literal_eval(label_mapping)
        except Exception:
          label_mapping = None
      if not isinstance(label_mapping, dict) or len(label_mapping) == 0:
        continue
      inv = {}
      for name, index in label_mapping.items():
        if isinstance(index, (int, np.integer)):
          inv.setdefault(int(index), str(name))
      if len(inv) == 0:
        continue
      max_index = max(inv.keys())
      return [inv.get(i, str(i)) for i in range(max_index + 1)]
    return []

  def _resolve_secondary_alias_to_canonical_flat(self) -> Dict[str, str]:
    alias_nested = self.cfg.get("SECONDARY_ALIAS_TO_CANONICAL", None)
    if not isinstance(alias_nested, dict):
      taxonomy = self.cfg.get("LABEL_TAXONOMY", {})
      alias_nested = taxonomy.get("secondary_alias_to_canonical", {}) if isinstance(taxonomy, dict) else {}
    flat: Dict[str, str] = {}
    if isinstance(alias_nested, dict):
      for mapping in alias_nested.values():
        if not isinstance(mapping, dict):
          continue
        for alias_name, canonical_name in mapping.items():
          flat[str(alias_name)] = str(canonical_name)
    for canonical_name in self.secondary_class_names:
      flat.setdefault(str(canonical_name), str(canonical_name))
    return flat

  def _build_secondary_cm_row_labels(self, canonical_names: List[str]) -> List[str]:
    rows: List[str] = []
    alias_map = self.secondary_alias_to_canonical
    for canonical in canonical_names:
      rows.append(canonical)
      aliases = sorted({
        alias
        for alias, mapped in alias_map.items()
        if mapped == canonical and alias != canonical
      })
      for alias in aliases:
        rows.append(f"{canonical}-{alias}")
    return rows

  def _resolve_secondary_cm_row_key(
    self,
    raw_name: Optional[str],
    canonical_label: int,
    canonical_names: List[str],
  ) -> str:
    if canonical_label < 0 or canonical_label >= len(canonical_names):
      return str(raw_name or canonical_label)
    canonical = canonical_names[int(canonical_label)]
    raw = str(raw_name).strip() if raw_name is not None else canonical
    if raw == "" or raw == canonical:
      return canonical
    return f"{canonical}-{raw}"

  def _resolve_secondary_class_names_from_cfg(self):
    return self._resolve_secondary_canonical_class_names_from_cfg()

  def _is_long_text(self, text: str):
    return (len(text) > 48) or ("/" in text) or ("\\" in text)

  def _render_value_html(self, value: Any):
    value = self._format_plain(value)
    if isinstance(value, (dict, list)):
      json_text = json.dumps(value, ensure_ascii=False, indent=2)
      return (
        "<div class='scroll-x'>"
        f"<pre>{html.escape(json_text)}</pre>"
        "</div>"
      )
    text = html.escape(str(value))
    if self._is_long_text(str(value)):
      return f"<div class='scroll-x'>{text}</div>"
    return text

  def _collect_dataset_info(self, dataloader):
    if dataloader is None:
      return None
    dataset = dataloader.dataset
    info = dict(
      size=len(dataset),
      desc=getattr(dataset, "desc", str(dataset)),
      class_names=list(getattr(dataset, "class_names", [])),
      split_stat=self._to_plain(getattr(dataset, "split_stat", None)),
      split_file=getattr(dataset, "split_file", None),
      split_diag=self._to_plain(getattr(dataset, "split_diag", None)),
      split_diag_file=getattr(dataset, "split_diag_file", None),
    )

    labels = None
    if hasattr(dataset, "annotations") and isinstance(dataset.annotations, dict):
      labels = dataset.annotations.get("label", None)

    if labels is not None:
      class_names = info["class_names"]
      if len(class_names) == 0:
        max_label = int(max(labels)) if len(labels) > 0 else -1
        class_names = [str(i) for i in range(max_label + 1)]
      if self._is_generic_class_names(class_names):
        fallback_names = self._resolve_class_names_from_cfg(expected_num_classes=len(class_names))
        if isinstance(fallback_names, list) and len(fallback_names) > 0:
          class_names = fallback_names
      display_names = [self._display_class_name(i, name) for i, name in enumerate(class_names)]
      raw_dist = {name: 0 for name in display_names}
      for label in labels:
        label = int(label)
        if 0 <= label < len(display_names):
          raw_dist[display_names[label]] += 1
      sampled_dist = {name: 0 for name in display_names}
      indices = list(getattr(dataset, "indices", list(range(len(labels)))))
      for index in indices:
        label = int(labels[index])
        if 0 <= label < len(display_names):
          sampled_dist[display_names[label]] += 1
      info["raw_label_distribution"] = raw_dist
      info["sampled_label_distribution"] = sampled_dist
    return info

  def _collect_external_dataset_info(self, external_test_dataloaders):
    if not isinstance(external_test_dataloaders, dict):
      return {}
    external_info = {}
    for external_name, external_loader in external_test_dataloaders.items():
      info = self._collect_dataset_info(external_loader)
      if info is not None:
        external_info[str(external_name)] = info
    return external_info

  def _resolve_class_names(self):
    for key in ["valid", "test", "train"]:
      info = self.dataset_info.get(key, None)
      if info is not None and len(info.get("class_names", [])) > 0:
        class_names = info["class_names"]
        if not self._is_generic_class_names(class_names):
          return class_names
    cfg_class_names = self._resolve_class_names_from_cfg()
    if isinstance(cfg_class_names, list) and len(cfg_class_names) > 0:
      return cfg_class_names
    for key in ["valid", "test", "train"]:
      info = self.dataset_info.get(key, None)
      if info is not None and len(info.get("class_names", [])) > 0:
        return info["class_names"]
    metric_cfg = self.cfg.get("METRIC", dict())
    num_classes = (
      metric_cfg.get("acc", dict()).get("num_classes", None)
      or metric_cfg.get("auc", dict()).get("num_classes", None)
      or metric_cfg.get("f1", dict()).get("num_classes", None)
    )
    if num_classes is None:
      return []
    return [str(i) for i in range(int(num_classes))]

  def _get_report_cfg(self) -> Dict[str, Any]:
    report_cfg = self.cfg.get("REPORT", {})
    return report_cfg if isinstance(report_cfg, dict) else {}

  def _normalize_eval_path(self, path: Any) -> str:
    if path is None:
      return ""
    text = str(path).strip()
    if text == "":
      return ""
    try:
      return str(Path(text).resolve())
    except Exception:
      return text.rstrip("/")

  def _resolve_report_path_and_center_cols(self) -> Tuple[str, str, str]:
    report_cfg = self._get_report_cfg()
    source_cfg = self.cfg.get("BREXI_SOURCE", {})
    if not isinstance(source_cfg, dict):
      source_cfg = {}
    path_col = report_cfg.get("inner_test_path_col", None)
    if not isinstance(path_col, str) or path_col == "":
      path_col = source_cfg.get("mapped_file_col", "EMBEDDING_MAPPED")
    center_col = report_cfg.get("inner_test_center_col", None)
    if not isinstance(center_col, str) or center_col == "":
      center_col = source_cfg.get("center_col", "中心")
    split_col = source_cfg.get("split_col", "split")
    return str(path_col), str(center_col), str(split_col)

  def _load_center_path_map(
    self,
    *,
    split_file: Optional[str],
    split_name: str = "test",
  ) -> Dict[str, str]:
    if not isinstance(split_file, str) or split_file.strip() == "":
      print_log("Inner test center grouping: split_file is missing", level="WARNING")
      return {}
    split_path = Path(split_file)
    if not split_path.exists():
      print_log(f"Inner test center grouping: split file not found: {split_path}", level="WARNING")
      return {}

    path_col, center_col, split_col = self._resolve_report_path_and_center_cols()
    source_cfg = self.cfg.get("BREXI_SOURCE", {})
    sheet_name = "5-数据集"
    if isinstance(source_cfg, dict) and isinstance(source_cfg.get("sheet_name", None), str):
      sheet_name = source_cfg["sheet_name"]
    split_sheet_candidates = [f"{sheet_name}_split", sheet_name, 0]

    try:
      df = None
      last_exc = None
      for candidate in split_sheet_candidates:
        try:
          df = pd.read_excel(split_path, sheet_name=candidate)
          break
        except Exception as exc:
          last_exc = exc
          continue
      if df is None:
        raise last_exc if last_exc is not None else ValueError("failed to read split excel")
    except Exception as exc:
      print_log(f"Inner test center grouping: failed to read split file: {exc}", level="WARNING")
      return {}

    if split_col not in df.columns:
      print_log(f"Inner test center grouping: split column '{split_col}' not found", level="WARNING")
      return {}
    if center_col not in df.columns:
      print_log(f"Inner test center grouping: center column '{center_col}' not found", level="WARNING")
      return {}

    split_df = df[df[split_col].astype(str) == str(split_name)].copy()
    if len(split_df) == 0:
      return {}

    path_columns = []
    for candidate in [path_col, "EMBEDDING_MAPPED", "raw_file", "EMBEDDING"]:
      if candidate in split_df.columns and candidate not in path_columns:
        path_columns.append(candidate)

    center_map: Dict[str, str] = {}
    for _, row in split_df.iterrows():
      center_name = row.get(center_col, None)
      if pd.isna(center_name):
        continue
      center_text = str(center_name).strip()
      if center_text == "":
        continue
      for col in path_columns:
        path_value = row.get(col, None)
        if pd.isna(path_value):
          continue
        normalized = self._normalize_eval_path(path_value)
        if normalized != "":
          center_map[normalized] = center_text
        basename = Path(str(path_value).strip()).name
        if basename != "":
          center_map[basename] = center_text
    return center_map

  def _build_heuristic_center_path_map(self, h5_paths: List[str]) -> Dict[str, str]:
    center_map: Dict[str, str] = {}
    for path in h5_paths:
      if not isinstance(path, str) or path.strip() == "":
        continue
      text = path.lower()
      if "nbbldc" in text:
        center_name = "宁波病理中心"
      elif "shzs_emb" in text or "/shzs" in text:
        center_name = "复旦中山"
      else:
        continue
      normalized = self._normalize_eval_path(path)
      if normalized != "":
        center_map[normalized] = center_name
      basename = Path(path.strip()).name
      if basename != "":
        center_map[basename] = center_name
    return center_map

  def _should_group_inner_test_by_center(self, center_path_map: Dict[str, str]) -> bool:
    report_cfg = self._get_report_cfg()
    enable = report_cfg.get("inner_test_group_by_center", True)
    if not enable:
      return False
    unique_centers = {v for v in center_path_map.values() if isinstance(v, str) and v.strip() != ""}
    return len(unique_centers) > 1

  def _resolve_center_for_h5_path(self, h5_path: str, center_path_map: Dict[str, str]) -> str:
    if not isinstance(h5_path, str) or h5_path.strip() == "":
      return ""
    normalized = self._normalize_eval_path(h5_path)
    if normalized in center_path_map:
      return center_path_map[normalized]
    basename = Path(h5_path.strip()).name
    if basename in center_path_map:
      return center_path_map[basename]
    return ""

  def _resolve_h5_path_from_item(self, item: Any) -> str:
    if isinstance(item, dict):
      meta = item.get("meta", {})
    else:
      meta = getattr(item, "meta", {})
    if not isinstance(meta, dict):
      meta = {}
    for key in ["h5_path", "file", "path"]:
      value = meta.get(key, None)
      if isinstance(value, str) and value.strip():
        return value.strip()
    return ""

  def _resolve_task_output(self, item: Any, task_key: Optional[str]):
    output = item.get("output", None) if isinstance(item, dict) else getattr(item, "output", None)
    if output is None:
      return None
    if isinstance(task_key, str) and isinstance(output, dict) and task_key in output and isinstance(output[task_key], dict):
      return output[task_key]
    return output

  def _extract_eval_samples(
    self,
    result_file: Path,
    task_key: Optional[str] = None,
    *,
    include_conditional: bool = False,
  ) -> List[Dict[str, Any]]:
    if not Path(result_file).exists():
      return []
    result = mmengine.load(result_file)
    batch_info = result.get("batch_info", [])
    samples: List[Dict[str, Any]] = []
    for item in batch_info:
      label = item.get("label", None) if isinstance(item, dict) else getattr(item, "label", None)
      gt_task_key = task_key
      if task_key == "label_secondary_conditional":
        gt_task_key = "label_secondary"
      if isinstance(task_key, str) and task_key != "label":
        label = item.get(gt_task_key, None) if isinstance(item, dict) else getattr(item, gt_task_key, None)
      output = self._resolve_task_output(item, task_key)
      if output is None:
        continue
      softmax = output.get("softmax", None) if isinstance(output, dict) else getattr(output, "softmax", None)
      pred = output.get("labels", None) if isinstance(output, dict) else getattr(output, "labels", None)
      if label is None or softmax is None or pred is None:
        continue
      label = int(torch.as_tensor(label).cpu().item())
      if label < 0:
        continue
      pred = int(torch.as_tensor(pred).cpu().item())
      softmax = torch.as_tensor(softmax).detach().cpu().float().numpy()
      sample = dict(
        label=label,
        pred=pred,
        prob=softmax,
        h5_path=self._resolve_h5_path_from_item(item),
      )
      label_secondary_name = (
        item.get("label_secondary_name", None)
        if isinstance(item, dict)
        else getattr(item, "label_secondary_name", None)
      )
      if label_secondary_name is not None and str(label_secondary_name).strip() != "":
        sample["label_secondary_name"] = str(label_secondary_name)
      if include_conditional and isinstance(task_key, str) and task_key == "label_secondary":
        root_output = item.get("output", None) if isinstance(item, dict) else getattr(item, "output", None)
        if isinstance(root_output, dict) and "label_secondary_conditional" in root_output:
          conditional_output = root_output["label_secondary_conditional"]
          if isinstance(conditional_output, dict):
            cond_pred = conditional_output.get("labels", None)
            cond_softmax = conditional_output.get("softmax", None)
            if cond_pred is not None:
              sample["conditional_pred"] = int(torch.as_tensor(cond_pred).cpu().item())
            if cond_softmax is not None:
              sample["conditional_prob"] = torch.as_tensor(cond_softmax).detach().cpu().float().numpy()
      samples.append(sample)
    return samples

  def _samples_to_arrays(self, samples: List[Dict[str, Any]]):
    if len(samples) == 0:
      return None, None, None
    labels = np.asarray([int(s["label"]) for s in samples])
    preds = np.asarray([int(s["pred"]) for s in samples])
    probs = np.asarray([s["prob"] for s in samples])
    return labels, preds, probs

  def _extract_eval_arrays(
    self,
    result_file: Path,
    task_key: Optional[str] = None,
    *,
    samples: Optional[List[Dict[str, Any]]] = None,
  ):
    if samples is None:
      samples = self._extract_eval_samples(result_file, task_key=task_key)
    return self._samples_to_arrays(samples)

  def _safe_metric_value(self, value: Any):
    if value is None:
      return "N/A"
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
      return "N/A"
    return self._format_float(float(value))

  def _compute_classification_metrics_from_arrays(
    self,
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
  ) -> Dict[str, Any]:
    if len(labels) == 0:
      return {}
    metrics: Dict[str, Any] = dict(
      n_samples=int(len(labels)),
      acc=self._safe_metric_value(accuracy_score(labels, preds)),
    )
    try:
      metrics["f1"] = self._safe_metric_value(
        f1_score(labels, preds, average="macro", zero_division=0)
      )
    except Exception:
      metrics["f1"] = "N/A"
    try:
      metrics["kappa"] = self._safe_metric_value(cohen_kappa_score(labels, preds))
    except Exception:
      metrics["kappa"] = "N/A"
    try:
      if probs.ndim == 2 and probs.shape[1] > 1 and len(np.unique(labels)) > 1:
        metrics["auc"] = self._safe_metric_value(
          roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        )
      else:
        metrics["auc"] = "N/A"
    except Exception:
      metrics["auc"] = "N/A"
    return metrics

  def _compute_subset_metrics(
    self,
    samples: List[Dict[str, Any]],
    *,
    include_conditional: bool = False,
  ) -> Dict[str, Any]:
    labels, preds, probs = self._samples_to_arrays(samples)
    if labels is None or preds is None or probs is None:
      return {}
    metrics = self._compute_classification_metrics_from_arrays(labels, preds, probs)
    if include_conditional:
      conditional_samples = [
        dict(label=s["label"], pred=s["conditional_pred"], prob=s["conditional_prob"])
        for s in samples
        if "conditional_pred" in s and "conditional_prob" in s
      ]
      cond_labels, cond_preds, cond_probs = self._samples_to_arrays(conditional_samples)
      if cond_labels is not None and cond_preds is not None and cond_probs is not None:
        conditional_metrics = self._compute_classification_metrics_from_arrays(
          cond_labels, cond_preds, cond_probs
        )
        metrics.update(
          {
            f"conditional_{key}": value
            for key, value in conditional_metrics.items()
            if key != "n_samples"
          }
        )
    return metrics

  def _group_samples_by_center(
    self,
    samples: List[Dict[str, Any]],
    center_path_map: Dict[str, str],
  ) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    unmatched = 0
    for sample in samples:
      center_name = self._resolve_center_for_h5_path(sample.get("h5_path", ""), center_path_map)
      if center_name == "":
        unmatched += 1
        continue
      grouped.setdefault(center_name, []).append(sample)
    if unmatched > 0:
      print_log(
        f"Inner test center grouping: {unmatched} samples could not be mapped to a center",
        level="WARNING",
      )
    return grouped, unmatched

  def _render_inner_test_group_block(
    self,
    *,
    title: str,
    metrics: Dict[str, Any],
    figures: Dict[str, str],
  ) -> str:
    metric_rows = {k: v for k, v in metrics.items() if k != "n_samples"}
    sample_count = metrics.get("n_samples", "N/A")
    fig_html = "".join([f"<h6>{k.upper()}</h6>{v}" for k, v in figures.items()])
    return (
      "<div class='inner-test-group'>"
      f"<h5>{html.escape(title)}</h5>"
      f"<p><span class='k'>n_samples</span><span class='v'>{self._render_value_html(sample_count)}</span></p>"
      f"{self._render_dict_as_table(metric_rows) if len(metric_rows) > 0 else '<p>No metrics available.</p>'}"
      f"{fig_html if fig_html != '' else '<p>No figures generated.</p>'}"
      "</div>"
    )

  def _render_inner_test_by_center_table(self, metrics_by_center: Dict[str, Dict[str, Any]]):
    if len(metrics_by_center) == 0:
      return "<p>N/A</p>"
    center_names = sorted(metrics_by_center.keys())
    preferred_rows = [
      "n_samples", "loss", "acc", "auc", "kappa", "f1",
      "conditional_acc", "conditional_auc", "conditional_kappa", "conditional_f1",
    ]
    keys_union = []
    seen = set()
    for key in preferred_rows:
      for center_name in center_names:
        if key in metrics_by_center[center_name]:
          keys_union.append(key)
          seen.add(key)
          break
    for center_name in center_names:
      for key in metrics_by_center[center_name].keys():
        if key in seen:
          continue
        keys_union.append(key)
        seen.add(key)
    head_cells = "".join([f"<th>{html.escape(name)}</th>" for name in center_names])
    rows = []
    for metric_key in keys_union:
      value_cells = []
      for center_name in center_names:
        value = metrics_by_center[center_name].get(metric_key, "N/A")
        value_cells.append(f"<td>{self._render_value_html(value)}</td>")
      rows.append(
        "<tr>"
        f"<th>{html.escape(metric_key)}</th>"
        + "".join(value_cells)
        + "</tr>"
      )
    return (
      "<div class='table-scroll-y'>"
      "<table class='flat-table compare-table'>"
      f"<tr><th>metric</th>{head_cells}</tr>"
      + "".join(rows)
      + "</table>"
      "</div>"
    )

  def _build_inner_test_eval_section(
    self,
    *,
    task_name: str,
    task_key: str,
    class_names: List[str],
    result_file: Optional[Path],
    full_metrics: Dict[str, Any],
    include_conditional: bool,
  ) -> Tuple[str, str]:
    if result_file is None or not Path(result_file).exists():
      return "<p>No Inner Test result file.</p>", ""

    test_info = self.dataset_info.get("test", {}) or {}
    split_file = test_info.get("split_file", None)
    if not isinstance(split_file, str) or split_file.strip() == "":
      source_cfg = self.cfg.get("BREXI_SOURCE", {})
      if isinstance(source_cfg, dict):
        split_file = source_cfg.get("output_split_file", None)
    samples = self._extract_eval_samples(
      Path(result_file),
      task_key=task_key,
      include_conditional=include_conditional,
    )
    center_path_map = self._load_center_path_map(split_file=split_file, split_name="test")
    if len(center_path_map) == 0 and self._get_report_cfg().get("inner_test_center_path_heuristic", True):
      center_path_map = self._build_heuristic_center_path_map(
        [str(s.get("h5_path", "")) for s in samples]
      )
      if len(center_path_map) > 0:
        print_log(
          "Inner test center grouping: using path heuristics because split file map is empty",
          level="WARNING",
        )
    group_by_center = self._should_group_inner_test_by_center(center_path_map)

    full_figures = self.build_eval_figures(
      result_file=Path(result_file),
      file_prefix=f"{task_name}_test_full",
      task_key=task_key,
      class_names=class_names,
      samples=samples,
    )
    full_metric_dict = dict(full_metrics)
    if "n_samples" not in full_metric_dict:
      full_metric_dict["n_samples"] = len(samples)

    blocks = [
      "<div class='card'>",
      "<h4>Inner Test</h4>",
      self._render_inner_test_group_block(
        title="全量",
        metrics=full_metric_dict,
        figures=full_figures,
      ),
    ]

    by_center_summary_table = ""
    if group_by_center:
      grouped_samples, _ = self._group_samples_by_center(samples, center_path_map)
      metrics_by_center: Dict[str, Dict[str, Any]] = {}
      blocks.append("<h5>中心分组</h5>")
      for center_name in sorted(grouped_samples.keys()):
        center_samples = grouped_samples[center_name]
        center_metrics = self._compute_subset_metrics(
          center_samples,
          include_conditional=include_conditional,
        )
        metrics_by_center[center_name] = center_metrics
        center_figures = self.build_eval_figures_from_samples(
          samples=center_samples,
          file_prefix=f"{task_name}_test_{center_name}",
          class_names=class_names,
          task_key=task_key,
        )
        blocks.append(
          self._render_inner_test_group_block(
            title=center_name,
            metrics=center_metrics,
            figures=center_figures,
          )
        )
      by_center_summary_table = (
        "<h4>Inner Test（中心分组）</h4>"
        + self._render_inner_test_by_center_table(metrics_by_center)
      )
    blocks.append("</div>")
    return "".join(blocks), by_center_summary_table

  def _chart_svg_line(
    self,
    *,
    chart_id: str,
    title: str,
    x_label: str,
    y_label: str,
    x_values: List[float],
    series_list: List[Dict[str, Any]],
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
  ):
    if len(x_values) == 0 or len(series_list) == 0:
      return "<p>N/A</p>"

    width = 860
    height = 430
    margin_left = 76
    margin_right = 20
    margin_top = 42
    margin_bottom = 58
    inner_w = width - margin_left - margin_right
    inner_h = height - margin_top - margin_bottom

    xs = [float(v) for v in x_values]
    all_y = []
    for series in series_list:
      for v in series["y"]:
        if v is None:
          continue
        all_y.append(float(v))
    if len(all_y) == 0:
      return "<p>N/A</p>"

    if x_range is None:
      x_min, x_max = min(xs), max(xs)
      if x_min == x_max:
        x_max = x_min + 1.0
    else:
      x_min, x_max = x_range
    if y_range is None:
      y_min, y_max = min(all_y), max(all_y)
      pad = max((y_max - y_min) * 0.08, 1e-4)
      y_min -= pad
      y_max += pad
      if y_min == y_max:
        y_max = y_min + 1.0
    else:
      y_min, y_max = y_range

    def _sx(value: float):
      return margin_left + (value - x_min) / (x_max - x_min) * inner_w

    def _sy(value: float):
      return margin_top + (1.0 - (value - y_min) / (y_max - y_min)) * inner_h

    grid_lines = []
    for i in range(6):
      x = margin_left + i * inner_w / 5.0
      y = margin_top + i * inner_h / 5.0
      grid_lines.append(f"<line x1='{x:.2f}' y1='{margin_top:.2f}' x2='{x:.2f}' y2='{margin_top + inner_h:.2f}' class='grid-line' />")
      grid_lines.append(f"<line x1='{margin_left:.2f}' y1='{y:.2f}' x2='{margin_left + inner_w:.2f}' y2='{y:.2f}' class='grid-line' />")

    x_ticks = []
    for i in range(6):
      value = x_min + (x_max - x_min) * i / 5.0
      x = _sx(value)
      label = self._format_float(value)
      x_ticks.append(f"<text x='{x:.2f}' y='{height - 28}' text-anchor='middle' class='axis-tick'>{html.escape(label)}</text>")
    y_ticks = []
    for i in range(6):
      value = y_min + (y_max - y_min) * (5 - i) / 5.0
      y = margin_top + i * inner_h / 5.0
      label = self._format_float(value)
      y_ticks.append(f"<text x='{margin_left - 8}' y='{y + 4:.2f}' text-anchor='end' class='axis-tick'>{html.escape(label)}</text>")

    line_blocks = []
    legend_buttons = []
    for i, series in enumerate(series_list):
      points = []
      circles = []
      for x_val, y_val in zip(xs, series["y"]):
        if y_val is None:
          continue
        px = _sx(float(x_val))
        py = _sy(float(y_val))
        points.append(f"{px:.2f},{py:.2f}")
        circles.append(f"<circle cx='{px:.2f}' cy='{py:.2f}' r='2.6' fill='{series['color']}' />")
      if len(points) == 0:
        continue
      series_id = f"{chart_id}_s{i}"
      line_blocks.append(
        f"<g class='series-group' data-series-id='{series_id}'>"
        f"<polyline points='{' '.join(points)}' fill='none' stroke='{series['color']}' stroke-width='2.4' stroke-linejoin='round' stroke-linecap='round' />"
        f"{''.join(circles)}"
        "</g>"
      )
      legend_buttons.append(
        f"<button class='legend-item active' type='button' data-series-target='{series_id}'>"
        f"<span class='legend-dot' style='background:{series['color']}'></span>"
        f"{html.escape(str(series['name']))}"
        "</button>"
      )

    if len(line_blocks) == 0:
      return "<p>N/A</p>"

    svg = (
      f"<svg class='line-chart-svg' viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)}'>"
      f"<text x='{width/2:.2f}' y='24' text-anchor='middle' class='chart-title'>{html.escape(title)}</text>"
      f"{''.join(grid_lines)}"
      f"<line x1='{margin_left}' y1='{margin_top + inner_h}' x2='{margin_left + inner_w}' y2='{margin_top + inner_h}' class='axis-line' />"
      f"<line x1='{margin_left}' y1='{margin_top}' x2='{margin_left}' y2='{margin_top + inner_h}' class='axis-line' />"
      f"{''.join(x_ticks)}"
      f"{''.join(y_ticks)}"
      f"<text x='{width/2:.2f}' y='{height - 8}' text-anchor='middle' class='axis-label'>{html.escape(x_label)}</text>"
      f"<text x='18' y='{height/2:.2f}' text-anchor='middle' transform='rotate(-90 18 {height/2:.2f})' class='axis-label'>{html.escape(y_label)}</text>"
      f"{''.join(line_blocks)}"
      "</svg>"
    )
    return (
      f"<div class='chart-shell interactive-chart' id='{chart_id}'>"
      f"<div class='legend-row'>{''.join(legend_buttons)}</div>"
      f"{svg}"
      "<script>"
      "(function(){"
      f"const root=document.getElementById('{chart_id}');"
      "if(!root){return;}"
      "root.querySelectorAll('.legend-item').forEach(function(btn){"
      "btn.addEventListener('click',function(){"
      "const target=btn.getAttribute('data-series-target');"
      "const line=root.querySelector(\".series-group[data-series-id='\"+target+\"']\");"
      "if(!line){return;}"
      "const active=btn.classList.toggle('active');"
      "line.style.display=active?'':'none';"
      "});"
      "});"
      "})();"
      "</script>"
      "</div>"
    )

  def _chart_secondary_alias_confusion_matrix(
    self,
    samples: List[Dict[str, Any]],
    canonical_class_names: List[str],
  ) -> str:
    if len(samples) == 0 or len(canonical_class_names) == 0:
      return "<p>N/A</p>"
    row_labels = self._build_secondary_cm_row_labels(canonical_class_names)
    row_index = {name: idx for idx, name in enumerate(row_labels)}
    n_cols = len(canonical_class_names)
    col_names = [
      self._display_class_name(i, name)
      for i, name in enumerate(canonical_class_names)
    ]

    def _ensure_row(row_key: str) -> int:
      if row_key not in row_index:
        row_index[row_key] = len(row_labels)
        row_labels.append(row_key)
      return row_index[row_key]

    counts: Dict[Tuple[int, int], int] = {}
    for sample in samples:
      canonical_label = int(sample["label"])
      pred = int(sample["pred"])
      if pred < 0 or pred >= n_cols:
        continue
      row_key = self._resolve_secondary_cm_row_key(
        sample.get("label_secondary_name"),
        canonical_label,
        canonical_class_names,
      )
      row_idx = _ensure_row(row_key)
      key = (row_idx, pred)
      counts[key] = counts.get(key, 0) + 1

    n_rows = len(row_labels)
    cm = np.zeros((n_rows, n_cols), dtype=int)
    for (row_idx, pred), value in counts.items():
      cm[row_idx, pred] += int(value)
    max_value = int(cm.max()) if cm.size > 0 else 1
    if max_value <= 0:
      max_value = 1

    rows = []
    for i in range(n_rows):
      cells = [f"<th>{html.escape(row_labels[i])}</th>"]
      for j in range(n_cols):
        value = int(cm[i, j])
        alpha = value / max_value
        bg = f"rgba(37, 99, 235, {0.10 + alpha * 0.82:.4f})"
        text_color = "#ffffff" if alpha > 0.55 else "#0f172a"
        cells.append(
          f"<td style='background:{bg};color:{text_color};'>{value}</td>"
        )
      rows.append("<tr>" + "".join(cells) + "</tr>")
    head_cells = "".join([f"<th>{html.escape(name)}</th>" for name in col_names])
    return (
      "<div class='cm-wrap'>"
      "<div class='cm-title'>Confusion Matrix (GT: alias前 / Pred: canonical)</div>"
      "<div class='scroll-x'>"
      "<table class='cm-table'>"
      f"<tr><th>True \\ Pred</th>{head_cells}</tr>"
      f"{''.join(rows)}"
      "</table>"
      "</div>"
      "</div>"
    )

  def _uses_secondary_alias_confusion_matrix(self, task_key: Optional[str]) -> bool:
    return task_key in ("label_secondary", "label_secondary_conditional")

  def _render_confusion_matrix_figure(
    self,
    *,
    samples: List[Dict[str, Any]],
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: List[str],
    task_key: Optional[str] = None,
  ) -> str:
    if self._uses_secondary_alias_confusion_matrix(task_key):
      return self._chart_secondary_alias_confusion_matrix(samples, class_names)
    return self._chart_confusion_matrix(labels, preds, class_names)

  def _chart_confusion_matrix(self, labels, preds, class_names):
    if len(labels) == 0:
      return "<p>N/A</p>"
    n_classes = max(int(max(labels)), int(max(preds))) + 1
    display_names = []
    for i in range(n_classes):
      if i < len(class_names):
        display_names.append(class_names[i])
      else:
        display_names.append(self._display_class_name(i))
    cm = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    max_value = int(cm.max()) if cm.size > 0 else 1
    if max_value <= 0:
      max_value = 1

    rows = []
    for i in range(n_classes):
      cells = [f"<th>{html.escape(display_names[i])}</th>"]
      for j in range(n_classes):
        value = int(cm[i, j])
        alpha = value / max_value
        bg = f"rgba(37, 99, 235, {0.10 + alpha * 0.82:.4f})"
        text_color = "#ffffff" if alpha > 0.55 else "#0f172a"
        cells.append(
          f"<td style='background:{bg};color:{text_color};'>{value}</td>"
        )
      rows.append("<tr>" + "".join(cells) + "</tr>")
    head_cells = "".join([f"<th>{html.escape(name)}</th>" for name in display_names])
    return (
      "<div class='cm-wrap'>"
      "<div class='cm-title'>Confusion Matrix</div>"
      "<div class='scroll-x'>"
      "<table class='cm-table'>"
      f"<tr><th>True \\ Pred</th>{head_cells}</tr>"
      f"{''.join(rows)}"
      "</table>"
      "</div>"
      "</div>"
    )

  def _plot_roc_curve(self, labels, probs, class_names):
    if probs.ndim != 2 or probs.shape[0] == 0:
      return None
    num_classes = probs.shape[1]
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    palette = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9"]
    fpr_grid = np.linspace(0.0, 1.0, 120)
    series = []
    for i in range(num_classes):
      y_true = y_bin[:, i]
      if len(np.unique(y_true)) < 2:
        continue
      fpr, tpr, _ = roc_curve(y_true, probs[:, i])
      roc_auc = auc(fpr, tpr)
      name = class_names[i] if i < len(class_names) else self._display_class_name(i)
      y_resampled = self._resample_xy(fpr.tolist(), tpr.tolist(), fpr_grid)
      series.append(
        dict(
          name=f"{name} (AUC={roc_auc:.4f})",
          color=palette[i % len(palette)],
          y=y_resampled,
        )
      )
    if len(series) == 0:
      return None
    chart_id = self._next_chart_id("roc")
    return self._chart_svg_line(
      chart_id=chart_id,
      title="ROC Curve (One-vs-Rest)",
      x_label="False Positive Rate",
      y_label="True Positive Rate",
      x_values=fpr_grid.tolist(),
      series_list=series,
      x_range=(0.0, 1.0),
      y_range=(0.0, 1.0),
    )

  def _resample_xy(self, x_values: List[float], y_values: List[float], grid: np.ndarray):
    if len(x_values) == 0:
      return [None for _ in grid]
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x_unique, idx = np.unique(x, return_index=True)
    y_unique = y[idx]
    if len(x_unique) == 1:
      return [float(y_unique[0]) for _ in grid]
    return np.interp(grid, x_unique, y_unique).tolist()

  def _plot_pr_curve(self, labels, probs, class_names):
    if probs.ndim != 2 or probs.shape[0] == 0:
      return None
    num_classes = probs.shape[1]
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    palette = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9"]
    recall_grid = np.linspace(0.0, 1.0, 120)
    series = []
    for i in range(num_classes):
      y_true = y_bin[:, i]
      if len(np.unique(y_true)) < 2:
        continue
      precision, recall, _ = precision_recall_curve(y_true, probs[:, i])
      ap = average_precision_score(y_true, probs[:, i])
      name = class_names[i] if i < len(class_names) else self._display_class_name(i)
      y_resampled = self._resample_xy(recall.tolist(), precision.tolist(), recall_grid)
      series.append(
        dict(
          name=f"{name} (AP={ap:.4f})",
          color=palette[i % len(palette)],
          y=y_resampled,
        )
      )
    if len(series) == 0:
      return None
    chart_id = self._next_chart_id("pr")
    return self._chart_svg_line(
      chart_id=chart_id,
      title="PR Curve (One-vs-Rest)",
      x_label="Recall",
      y_label="Precision",
      x_values=recall_grid.tolist(),
      series_list=series,
      x_range=(0.0, 1.0),
      y_range=(0.0, 1.0),
    )

  def build_eval_figures_from_samples(
    self,
    *,
    samples: List[Dict[str, Any]],
    file_prefix: str,
    class_names: Optional[List[str]] = None,
    task_key: Optional[str] = None,
  ) -> Dict[str, str]:
    _ = file_prefix
    labels, preds, probs = self._samples_to_arrays(samples)
    if labels is None or preds is None or probs is None:
      return {}
    if class_names is None:
      class_names = self.display_class_names
    output = dict()
    if roc_html := self._plot_roc_curve(labels, probs, class_names):
      output["roc"] = roc_html
    if pr_html := self._plot_pr_curve(labels, probs, class_names):
      output["pr"] = pr_html
    output["cm"] = self._render_confusion_matrix_figure(
      samples=samples,
      labels=labels,
      preds=preds,
      class_names=class_names,
      task_key=task_key,
    )
    return output

  def build_eval_figures(
    self,
    *,
    result_file: Path,
    file_prefix: str,
    task_key: Optional[str] = None,
    class_names: Optional[List[str]] = None,
    samples: Optional[List[Dict[str, Any]]] = None,
  ):
    _ = file_prefix
    if samples is None:
      samples = self._extract_eval_samples(result_file, task_key=task_key)
    labels, preds, probs = self._samples_to_arrays(samples)
    if labels is None or preds is None or probs is None:
      return {}
    if class_names is None:
      class_names = self.display_class_names
    output = dict()
    if roc_html := self._plot_roc_curve(labels, probs, class_names):
      output["roc"] = roc_html
    if pr_html := self._plot_pr_curve(labels, probs, class_names):
      output["pr"] = pr_html
    output["cm"] = self._render_confusion_matrix_figure(
      samples=samples,
      labels=labels,
      preds=preds,
      class_names=class_names,
      task_key=task_key,
    )
    return output

  def _render_dict_as_table(self, data: Dict[str, Any]):
    if data is None:
      return "<p>N/A</p>"
    rows = []
    for key, value in data.items():
      rows.append(
        "<tr>"
        f"<th>{html.escape(str(key))}</th>"
        f"<td>{self._render_value_html(value)}</td>"
        "</tr>"
      )
    return "<table class='flat-table'>" + "".join(rows) + "</table>"

  def _json_block(self, data):
    data = self._format_plain(data)
    json_text = json.dumps(data, ensure_ascii=False, indent=2)
    return f"<div class='scroll-x'><pre>{html.escape(json_text)}</pre></div>"

  def _render_dataset_section(self):
    split_cards = []
    for split in ["train", "valid", "test"]:
      info = self.dataset_info.get(split, None)
      if info is None:
        continue
      split_cards.append(
        "<div class='split-card'>"
        f"<h4>{split.upper()}</h4>"
        f"<p><span class='k'>size</span><span class='v'>{self._render_value_html(info.get('size', 'N/A'))}</span></p>"
        f"<p><span class='k'>desc</span><span class='v'>{self._render_value_html(info.get('desc', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_file</span><span class='v'>{self._render_value_html(info.get('split_file', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_stat</span><span class='v'>{self._render_value_html(info.get('split_stat', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_diag</span><span class='v'>{self._render_value_html(info.get('split_diag', 'N/A'))}</span></p>"
        "</div>"
      )

    labels = self.display_class_names
    if len(labels) == 0:
      labels = sorted(
        set(
          list((self.dataset_info.get("train") or {}).get("raw_label_distribution", {}).keys())
          + list((self.dataset_info.get("valid") or {}).get("raw_label_distribution", {}).keys())
          + list((self.dataset_info.get("test") or {}).get("raw_label_distribution", {}).keys())
        )
      )
    rows = []
    for label in labels:
      cols = [f"<td>{html.escape(label)}</td>"]
      for split in ["train", "valid", "test"]:
        info = self.dataset_info.get(split, {}) or {}
        raw = info.get("raw_label_distribution", {}) or {}
        sampled = info.get("sampled_label_distribution", {}) or {}
        raw_total = sum(raw.values()) if len(raw) > 0 else 0
        sampled_total = sum(sampled.values()) if len(sampled) > 0 else 0
        raw_count = int(raw.get(label, 0))
        sampled_count = int(sampled.get(label, 0))
        raw_ratio = (100.0 * raw_count / raw_total) if raw_total > 0 else 0.0
        sampled_ratio = (100.0 * sampled_count / sampled_total) if sampled_total > 0 else 0.0
        cols.append(
          "<td>"
          f"<div class='ratio-line'><b>raw</b>: {raw_count} ({self._format_float(raw_ratio)}%)</div>"
          f"<div class='ratio-line'><b>sampled</b>: {sampled_count} ({self._format_float(sampled_ratio)}%)</div>"
          "</td>"
        )
      rows.append("<tr>" + "".join(cols) + "</tr>")
    compare_table = (
      "<table class='compare-table'>"
      "<tr><th>label</th><th>train</th><th>valid</th><th>test</th></tr>"
      + "".join(rows)
      + "</table>"
    )
    external_cards = []
    for external_name, info in self.external_dataset_info.items():
      external_cards.append(
        "<div class='split-card'>"
        f"<h4>{html.escape(external_name.upper())}</h4>"
        f"<p><span class='k'>size</span><span class='v'>{self._render_value_html(info.get('size', 'N/A'))}</span></p>"
        f"<p><span class='k'>desc</span><span class='v'>{self._render_value_html(info.get('desc', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_file</span><span class='v'>{self._render_value_html(info.get('split_file', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_stat</span><span class='v'>{self._render_value_html(info.get('split_stat', 'N/A'))}</span></p>"
        f"<p><span class='k'>split_diag</span><span class='v'>{self._render_value_html(info.get('split_diag', 'N/A'))}</span></p>"
        "</div>"
      )

    external_compare_table = ""
    if len(self.external_dataset_info) > 0:
      external_labels = sorted(
        set(
          key
          for info in self.external_dataset_info.values()
          for key in (info.get("raw_label_distribution", {}) or {}).keys()
        )
      )
      external_rows = []
      external_names = list(self.external_dataset_info.keys())
      for label in external_labels:
        cols = [f"<td>{html.escape(label)}</td>"]
        for external_name in external_names:
          info = self.external_dataset_info.get(external_name, {}) or {}
          raw = info.get("raw_label_distribution", {}) or {}
          sampled = info.get("sampled_label_distribution", {}) or {}
          raw_total = sum(raw.values()) if len(raw) > 0 else 0
          sampled_total = sum(sampled.values()) if len(sampled) > 0 else 0
          raw_count = int(raw.get(label, 0))
          sampled_count = int(sampled.get(label, 0))
          raw_ratio = (100.0 * raw_count / raw_total) if raw_total > 0 else 0.0
          sampled_ratio = (100.0 * sampled_count / sampled_total) if sampled_total > 0 else 0.0
          cols.append(
            "<td>"
            f"<div class='ratio-line'><b>raw</b>: {raw_count} ({self._format_float(raw_ratio)}%)</div>"
            f"<div class='ratio-line'><b>sampled</b>: {sampled_count} ({self._format_float(sampled_ratio)}%)</div>"
            "</td>"
          )
        external_rows.append("<tr>" + "".join(cols) + "</tr>")
      external_headers = "".join([f"<th>{html.escape(name)}</th>" for name in external_names])
      external_compare_table = (
        "<h4>External Label Distribution</h4>"
        "<table class='compare-table'>"
        f"<tr><th>label</th>{external_headers}</tr>"
        + "".join(external_rows)
        + "</table>"
      )

    return (
      "<div class='dataset-grid'>"
      f"{''.join(split_cards)}"
      "</div>"
      "<div class='dataset-grid'>"
      f"{''.join(external_cards)}"
      "</div>"
      "<div class='scroll-x'>"
      f"{compare_table}"
      f"{external_compare_table}"
      "</div>"
    )

  def _render_epoch_table(self, epoch_records: List[Dict[str, Any]]):
    rows = []
    for item in sorted(epoch_records, key=lambda x: x.get("epoch", -1)):
      rows.append(
        "<tr>"
        f"<td>{self._render_value_html(item.get('epoch', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('valid_loss', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('metrics', {}).get('acc', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('metrics', {}).get('auc', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('metrics', {}).get('kappa', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('metrics', {}).get('f1', 'N/A'))}</td>"
        f"<td>{self._render_value_html(item.get('checkpoint', 'N/A'))}</td>"
        "</tr>"
      )
    return (
      "<table class='flat-table'>"
      "<tr><th>epoch</th><th>valid_loss</th><th>acc</th><th>auc</th><th>kappa</th><th>f1</th><th>checkpoint</th></tr>"
      + "".join(rows)
      + "</table>"
    )

  def _build_valid_loss_chart(self, epoch_records: List[Dict[str, Any]]):
    points = []
    for item in sorted(epoch_records, key=lambda x: x.get("epoch", -1)):
      epoch = item.get("epoch", None)
      loss = item.get("valid_loss", None)
      if isinstance(epoch, int) and isinstance(loss, (int, float)):
        points.append((epoch, float(loss)))
    if len(points) == 0:
      return None
    chart_id = self._next_chart_id("valid_loss")
    return self._chart_svg_line(
      chart_id=chart_id,
      title="Valid Loss Trend",
      x_label="Epoch",
      y_label="Valid Loss",
      x_values=[float(p[0]) for p in points],
      series_list=[dict(name="valid_loss", color="#2563eb", y=[p[1] for p in points])],
    )

  def _build_epoch_metric_chart(self, epoch_records: List[Dict[str, Any]]):
    points = sorted(epoch_records, key=lambda x: x.get("epoch", -1))
    epochs = [int(v["epoch"]) for v in points if isinstance(v.get("epoch", None), int)]
    if len(epochs) == 0:
      return None
    metrics_to_show = [
      ("valid_loss", "#2563eb"),
      ("loss", "#f59e0b"),
      ("acc", "#10b981"),
      ("auc", "#ef4444"),
      ("kappa", "#8b5cf6"),
      ("f1", "#0ea5e9"),
    ]
    series = []
    for key, color in metrics_to_show:
      values = []
      for item in points:
        if not isinstance(item.get("epoch", None), int):
          continue
        if key == "valid_loss":
          value = item.get("valid_loss", None)
        else:
          value = (item.get("metrics", {}) or {}).get(key, None)
        values.append(float(value) if isinstance(value, (int, float)) else None)
      if any(v is not None for v in values):
        series.append(dict(name=key, color=color, y=values))
    if len(series) == 0:
      return None
    chart_id = self._next_chart_id("epoch_metric")
    return self._chart_svg_line(
      chart_id=chart_id,
      title="Epoch Metrics Trend",
      x_label="Epoch",
      y_label="Metric Value",
      x_values=[float(v) for v in epochs],
      series_list=series,
    )

  def _build_prefixed_epoch_metric_chart(
    self,
    *,
    epoch_records: List[Dict[str, Any]],
    metric_prefix: str,
    title: str,
  ):
    points = sorted(epoch_records, key=lambda x: x.get("epoch", -1))
    epochs = [int(v["epoch"]) for v in points if isinstance(v.get("epoch", None), int)]
    if len(epochs) == 0:
      return None
    metrics_to_show = [
      ("loss", "#f59e0b"),
      ("acc", "#10b981"),
      ("auc", "#ef4444"),
      ("kappa", "#8b5cf6"),
      ("f1", "#0ea5e9"),
    ]
    series = []
    for key, color in metrics_to_show:
      values = []
      full_key = f"{metric_prefix}{key}"
      for item in points:
        if not isinstance(item.get("epoch", None), int):
          continue
        metric_item = item.get("metrics", {}) or {}
        value = metric_item.get(full_key, None)
        values.append(float(value) if isinstance(value, (int, float)) else None)
      if any(v is not None for v in values):
        series.append(dict(name=key, color=color, y=values))
    if len(series) == 0:
      return None
    chart_id = self._next_chart_id(f"epoch_metric_{metric_prefix.strip('_')}")
    return self._chart_svg_line(
      chart_id=chart_id,
      title=title,
      x_label="Epoch",
      y_label="Metric Value",
      x_values=[float(v) for v in epochs],
      series_list=series,
    )

  def _build_conclusion_section(
    self,
    *,
    epoch_records: List[Dict[str, Any]],
    best_valid_epoch: Optional[int],
    best_valid_loss: Optional[float],
    test_metrics: Dict[str, Any],
    test_result_file: Optional[Path],
  ):
    lines = []
    if best_valid_epoch is not None:
      loss_text = self._format_float(best_valid_loss) if isinstance(best_valid_loss, (int, float)) else "N/A"
      lines.append(f"最佳验证轮次为 Epoch {best_valid_epoch}，对应 valid loss 为 {loss_text}。")
    if len(test_metrics) > 0:
      auc_text = self._format_plain(test_metrics.get("auc", "N/A"))
      acc_text = self._format_plain(test_metrics.get("acc", "N/A"))
      f1_text = self._format_plain(test_metrics.get("f1", "N/A"))
      kappa_text = self._format_plain(test_metrics.get("kappa", "N/A"))
      lines.append(
        "测试集关键指标："
        f"AUC={auc_text}，ACC={acc_text}，F1={f1_text}，Kappa={kappa_text}。"
      )

    train_dist = (self.dataset_info.get("train") or {}).get("raw_label_distribution", {}) or {}
    if len(train_dist) > 1:
      counts = [int(v) for v in train_dist.values()]
      max_count = max(counts)
      min_count = max(1, min(counts))
      imbalance_ratio = max_count / min_count
      if imbalance_ratio >= 3.0:
        lines.append(f"训练集类别不均衡明显（最大/最小约 {self._format_float(imbalance_ratio)} 倍），建议加强重采样或类别加权。")

    if test_result_file is not None and Path(test_result_file).exists():
      labels, preds, _ = self._extract_eval_arrays(test_result_file)
      if labels is not None and preds is not None and len(labels) > 0:
        cm = confusion_matrix(labels, preds, labels=list(range(max(max(labels), max(preds)) + 1)))
        recalls = []
        for i in range(cm.shape[0]):
          denom = cm[i, :].sum()
          recall = 0.0 if denom <= 0 else float(cm[i, i]) / float(denom)
          recalls.append(recall)
        worst_index = int(np.argmin(recalls)) if len(recalls) > 0 else 0
        if len(recalls) > 0:
          worst_label = self.display_class_names[worst_index] if worst_index < len(self.display_class_names) else str(worst_index)
          lines.append(
            f"分类薄弱类别为 {worst_label}（召回约 {self._format_float(100.0 * recalls[worst_index])}%），"
            "建议增加该类样本、进行针对性增强并在损失函数中提高该类权重。"
          )

    lines.append("后续优化方向：可尝试 focal loss + class weight、分层抽样、hard example mining，并结合阈值调优提升临床敏感类别召回。")
    items = "".join([f"<li>{line}</li>" for line in lines])
    return (
      "<div class='card' id='conclusion'>"
      "<h3>Conclusion And Next Steps</h3>"
      f"<ul class='insight-list'>{items}</ul>"
      "</div>"
    )

  def _render_header(self, *, title: str, subtitle: str, signature: Optional[str] = None):
    signature_text = html.escape(str(signature if signature is not None else self.signature))
    return (
      "<header class='hero'>"
      f"<h1>{html.escape(title)}</h1>"
      f"<p>{html.escape(subtitle)} | signature={signature_text}</p>"
      "</header>"
      "<nav class='report-nav'>"
      "<a href='#summary'>Summary</a>"
      "<a href='#trend'>Trend</a>"
      "<a href='#figures'>Figures</a>"
      "<a href='#dataset'>Dataset</a>"
      "<a href='#conclusion'>Conclusion</a>"
      "</nav>"
    )

  def _save_html(self, path: Path, body: str):
    template = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Experiment Report</title>
  <style>
    :root {{
      --bg: #eef3fb;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --line: #dbe5f3;
      --brand-a: #0b2f78;
      --brand-b: #1546b5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "Noto Sans CJK SC", Arial, sans-serif;
      line-height: 1.45;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; padding: 20px; }}
    .hero {{
      border-radius: 14px;
      background: linear-gradient(120deg, var(--brand-a), var(--brand-b));
      color: #f8fafc;
      padding: 26px 28px;
      box-shadow: 0 10px 28px rgba(11, 47, 120, 0.28);
    }}
    .hero h1 {{ margin: 0; font-size: 34px; font-weight: 800; letter-spacing: 0.2px; }}
    .hero p {{ margin: 8px 0 0; color: rgba(248, 250, 252, 0.9); }}
    .report-nav {{
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
    }}
    .report-nav a {{
      color: #1d4ed8;
      text-decoration: none;
      font-weight: 700;
      font-size: 13px;
      padding: 4px 8px;
      border-radius: 8px;
    }}
    .report-nav a:hover {{ background: #eff6ff; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
      margin-top: 16px;
      box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
    }}
    h3 {{ margin: 0 0 12px; font-size: 24px; }}
    h4 {{ margin: 18px 0 8px; font-size: 19px; }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
    }}
    .metric {{
      background: #f8fbff;
      border: 1px solid #d7e4fb;
      border-radius: 12px;
      padding: 10px 12px;
    }}
    .metric .label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
    .metric .value {{ margin-top: 2px; font-size: 22px; font-weight: 800; overflow-x: auto; white-space: nowrap; }}
    .line-chart-svg {{ width: 100%; height: auto; display: block; border-radius: 12px; background: #fff; border: 1px solid #dbe5f3; }}
    .chart-shell {{ border: 1px solid #d7e3f4; border-radius: 12px; padding: 10px; background: #fdfefe; }}
    .legend-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }}
    .legend-item {{
      border: 1px solid #cdd8ea;
      background: #f8fafc;
      color: #0f172a;
      border-radius: 999px;
      padding: 5px 10px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      font-weight: 700;
    }}
    .legend-item.active {{ background: #e9f1ff; border-color: #90b4f8; }}
    .legend-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
    .grid-line {{ stroke: #e7edf8; stroke-width: 1; }}
    .axis-line {{ stroke: #94a3b8; stroke-width: 1.2; }}
    .axis-tick {{ fill: #475569; font-size: 11px; }}
    .axis-label {{ fill: #1f2937; font-size: 13px; font-weight: 600; }}
    .chart-title {{ fill: #0f172a; font-size: 18px; font-weight: 700; }}
    .scroll-x {{ overflow-x: auto; white-space: nowrap; width: 100%; }}
    pre {{ white-space: pre; background: #0f172a; color: #f8fafc; padding: 12px; border-radius: 10px; overflow: auto; }}
    table {{ border-collapse: collapse; width: 100%; }}
    .flat-table th, .flat-table td {{ border-bottom: 1px solid #e2e8f0; padding: 8px; text-align: left; vertical-align: top; }}
    .flat-table th {{ background: #f8fafc; min-width: 120px; }}
    .analysis-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
    .analysis-card {{
      border: 1px solid #d7e4fb;
      border-radius: 12px;
      padding: 12px;
      background: #fbfdff;
    }}
    .analysis-card h4 {{ margin: 0 0 8px; font-size: 17px; color: #1d4ed8; }}
    .table-scroll-y {{
      max-height: 420px;
      overflow-y: auto;
      overflow-x: auto;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      background: #ffffff;
    }}
    .table-scroll-y .flat-table th {{ position: sticky; top: 0; z-index: 2; }}
    .dataset-grid {{ display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 12px; margin-bottom: 12px; }}
    .split-card {{ border: 1px solid #d7e4fb; border-radius: 12px; padding: 10px; background: #fbfdff; }}
    .split-card h4 {{ margin: 0 0 8px; font-size: 17px; color: #1d4ed8; }}
    .split-card p {{ margin: 6px 0; display: grid; grid-template-columns: 88px 1fr; gap: 6px; }}
    .split-card .k {{ color: #64748b; font-weight: 700; }}
    .split-card .v {{ color: #0f172a; overflow: hidden; }}
    .compare-table th, .compare-table td {{ border-bottom: 1px solid #e2e8f0; padding: 8px; text-align: left; vertical-align: top; }}
    .compare-table th {{ background: #f8fafc; }}
    .ratio-line {{ font-size: 12px; color: #334155; }}
    .cm-wrap {{ border: 1px solid #d8e4f8; border-radius: 12px; padding: 10px; background: #fbfdff; }}
    .cm-title {{ font-size: 16px; font-weight: 800; margin-bottom: 8px; }}
    .cm-table th, .cm-table td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: center; white-space: nowrap; }}
    .cm-table th:first-child, .cm-table td:first-child {{ text-align: left; position: sticky; left: 0; background: #fff; z-index: 1; }}
    .insight-list {{ margin: 0; padding-left: 18px; display: grid; gap: 8px; }}
    @media (max-width: 980px) {{
      .dataset-grid {{ grid-template-columns: 1fr; }}
      .analysis-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    {body}
  </div>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template, encoding="utf-8")
    return path

  def write_epoch_report(
    self,
    *,
    epoch: int,
    phase: str,
    metrics: Dict[str, Any],
    result_file: Path,
    checkpoint_file: Optional[Path] = None,
    best_valid_epoch: Optional[int] = None,
  ):
    metrics_plain = self._to_plain(metrics)
    if any(key.startswith("label_") for key in metrics_plain.keys()):
      self._write_epoch_task_report(
        epoch=epoch,
        phase=phase,
        metrics_plain=metrics_plain,
        result_file=result_file,
        checkpoint_file=checkpoint_file,
        best_valid_epoch=best_valid_epoch,
        task_name="primary",
        metric_prefix="label_",
        task_key="label",
        class_names=self.display_class_names,
      )
      self._write_epoch_task_report(
        epoch=epoch,
        phase=phase,
        metrics_plain=metrics_plain,
        result_file=result_file,
        checkpoint_file=checkpoint_file,
        best_valid_epoch=best_valid_epoch,
        task_name="marginal",
        metric_prefix="label_secondary_",
        task_key="label_secondary",
        class_names=self.display_secondary_class_names,
      )
      self._write_epoch_task_report(
        epoch=epoch,
        phase=phase,
        metrics_plain=metrics_plain,
        result_file=result_file,
        checkpoint_file=checkpoint_file,
        best_valid_epoch=best_valid_epoch,
        task_name="conditional",
        metric_prefix="label_secondary_conditional_",
        task_key="label_secondary_conditional",
        class_names=self.display_secondary_class_names,
      )
      return dict(
        primary=self.results_dir / f"epoch{epoch}_primary.html",
        marginal=self.results_dir / f"epoch{epoch}_marginal.html",
        conditional=self.results_dir / f"epoch{epoch}_conditional.html",
      )

    figures = self.build_eval_figures(result_file=result_file, file_prefix=f"epoch{epoch}_{phase}")
    metric_cards = []
    for key, value in metrics_plain.items():
      metric_cards.append(
        f"<div class='metric'><div class='label'>{html.escape(str(key))}</div>"
        f"<div class='value'>{self._render_value_html(value)}</div></div>"
      )

    eval_blocks = []
    for key in ["roc", "pr", "cm"]:
      if key in figures:
        eval_blocks.append(f"<h4>{key.upper()}</h4>{figures[key]}")
    header = self._render_header(
      title=f"Epoch {epoch} Report",
      subtitle=f"phase={phase} | best_valid_epoch={best_valid_epoch}",
      signature=self.signature,
    )
    body = (
      f"{header}"
      "<section class='card' id='summary'>"
      "<h3>Summary</h3>"
      f"<div class='metric-grid'>{''.join(metric_cards)}</div>"
      "</section>"
      "<section class='card'>"
      "<h3>Artifacts</h3>"
      f"{self._render_dict_as_table(dict(result_file=str(result_file), checkpoint_file=str(checkpoint_file) if checkpoint_file else 'N/A', best_valid_epoch=best_valid_epoch))}"
      "</section>"
      f"<section class='card' id='figures'><h3>Eval Figures</h3>{''.join(eval_blocks) if len(eval_blocks) > 0 else '<p>No figures generated.</p>'}</section>"
      f"<section class='card' id='dataset'><h3>Dataset Distribution</h3>{self._render_dataset_section()}</section>"
      f"<section class='card'><h3>Model</h3><pre>{html.escape(self.model_desc)}</pre></section>"
      f"<section class='card'><h3>MODEL Config</h3>{self._json_block(self.cfg.MODEL)}</section>"
      f"<section class='card'><h3>RUNNER Config</h3>{self._json_block(self.cfg.RUNNER)}</section>"
      f"<section class='card'><h3>METRIC Config</h3>{self._json_block(self.cfg.METRIC)}</section>"
    )
    report_file = self.results_dir / f"epoch{epoch}.html"
    self._save_html(report_file, body)
    return report_file

  def _write_epoch_task_report(
    self,
    *,
    epoch: int,
    phase: str,
    metrics_plain: Dict[str, Any],
    result_file: Path,
    checkpoint_file: Optional[Path],
    best_valid_epoch: Optional[int],
    task_name: str,
    metric_prefix: str,
    task_key: str,
    class_names: List[str],
  ):
    task_metrics = {}
    for key, value in metrics_plain.items():
      if key.startswith(metric_prefix):
        task_metrics[key[len(metric_prefix):]] = value
    if len(task_metrics) == 0:
      return None
    figures = self.build_eval_figures(
      result_file=result_file,
      file_prefix=f"epoch{epoch}_{phase}_{task_name}",
      task_key=task_key,
      class_names=class_names,
    )
    metric_cards = []
    for key, value in task_metrics.items():
      metric_cards.append(
        f"<div class='metric'><div class='label'>{html.escape(str(key))}</div>"
        f"<div class='value'>{self._render_value_html(value)}</div></div>"
      )
    eval_blocks = []
    for key in ["roc", "pr", "cm"]:
      if key in figures:
        eval_blocks.append(f"<h4>{key.upper()}</h4>{figures[key]}")
    header = self._render_header(
      title=f"Epoch {epoch} Report ({task_name})",
      subtitle=f"phase={phase} | best_valid_epoch={best_valid_epoch}",
      signature=self.signature,
    )
    body = (
      f"{header}"
      "<section class='card' id='summary'>"
      "<h3>Summary</h3>"
      f"<div class='metric-grid'>{''.join(metric_cards)}</div>"
      "</section>"
      "<section class='card'>"
      "<h3>Artifacts</h3>"
      f"{self._render_dict_as_table(dict(result_file=str(result_file), checkpoint_file=str(checkpoint_file) if checkpoint_file else 'N/A', best_valid_epoch=best_valid_epoch, task=task_name))}"
      "</section>"
      f"<section class='card' id='figures'><h3>Eval Figures</h3>{''.join(eval_blocks) if len(eval_blocks) > 0 else '<p>No figures generated.</p>'}</section>"
      f"<section class='card' id='dataset'><h3>Dataset Distribution</h3>{self._render_dataset_section()}</section>"
      f"<section class='card'><h3>Model</h3><pre>{html.escape(self.model_desc)}</pre></section>"
      f"<section class='card'><h3>MODEL Config</h3>{self._json_block(self.cfg.MODEL)}</section>"
      f"<section class='card'><h3>RUNNER Config</h3>{self._json_block(self.cfg.RUNNER)}</section>"
      f"<section class='card'><h3>METRIC Config</h3>{self._json_block(self.cfg.METRIC)}</section>"
    )
    report_file = self.results_dir / f"epoch{epoch}_{task_name}.html"
    self._save_html(report_file, body)
    return report_file

  def write_final_report(
    self,
    *,
    epoch_records: List[Dict[str, Any]],
    best_valid_epoch: Optional[int],
    best_valid_loss: Optional[float],
    best_valid_ckpt: Optional[Path],
    analysis_result_files: Optional[Dict[str, Path]] = None,
    analysis_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
    test_result_file: Optional[Path] = None,
    test_metrics: Optional[Dict[str, Any]] = None,
    external_result_files: Optional[Dict[str, Path]] = None,
    external_test_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
  ):
    test_metrics_probe = self._to_plain(test_metrics or {})
    if any(key.startswith("label_") for key in test_metrics_probe.keys()):
      return self._write_final_report_multitask(
        epoch_records=epoch_records,
        best_valid_epoch=best_valid_epoch,
        best_valid_loss=best_valid_loss,
        best_valid_ckpt=best_valid_ckpt,
        analysis_result_files=analysis_result_files or {},
        analysis_metrics=analysis_metrics or {},
        external_result_files=external_result_files or {},
        external_test_metrics=external_test_metrics or {},
      )

    def _normalize_epoch_records_for_trend(records: List[Dict[str, Any]]):
      normalized = []
      for item in records:
        epoch = item.get("epoch", None)
        if not isinstance(epoch, int):
          continue
        metrics_plain = self._to_plain(item.get("metrics", {}) or {})
        valid_loss = item.get("valid_loss", None)
        if isinstance(valid_loss, torch.Tensor):
          valid_loss = self._to_plain(valid_loss)
        if isinstance(valid_loss, list):
          valid_loss = valid_loss[0] if len(valid_loss) > 0 else None
        if not isinstance(valid_loss, (int, float)):
          valid_loss = metrics_plain.get("loss", None)
          if isinstance(valid_loss, list):
            valid_loss = valid_loss[0] if len(valid_loss) > 0 else None
        normalized.append(
          dict(
            epoch=epoch,
            valid_loss=(float(valid_loss) if isinstance(valid_loss, (int, float)) else None),
            metrics=metrics_plain,
            checkpoint=item.get("checkpoint", None),
            result_file=item.get("result_file", None),
          )
        )
      return normalized

    def _load_epoch_records_from_results():
      records = []
      for result_file in sorted(self.results_dir.glob("epoch_*.pkl")):
        stem = result_file.stem
        epoch_text = stem.replace("epoch_", "")
        if not epoch_text.isdigit():
          continue
        epoch = int(epoch_text)
        payload = mmengine.load(result_file)
        payload_metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}
        payload_metrics = self._to_plain(payload_metrics or {})
        valid_loss = payload_metrics.get("loss", None)
        if isinstance(valid_loss, list):
          valid_loss = valid_loss[0] if len(valid_loss) > 0 else None
        records.append(
          dict(
            epoch=epoch,
            valid_loss=(float(valid_loss) if isinstance(valid_loss, (int, float)) else None),
            metrics=payload_metrics,
            checkpoint=None,
            result_file=str(result_file),
          )
        )
      return records

    def _render_metric_value_table(title: str, metric_items: Dict[str, Any]):
      rows = []
      for key, value in metric_items.items():
        rows.append(
          "<tr>"
          f"<th>{html.escape(str(key))}</th>"
          f"<td>{self._render_value_html(value)}</td>"
          "</tr>"
        )
      return (
        f"<h4>{html.escape(title)}</h4>"
        "<table class='flat-table'>"
        + "".join(rows)
        + "</table>"
      )

    def _render_external_summary_table(metrics_by_external: Dict[str, Dict[str, Any]]):
      columns = ["loss", "acc", "auc", "kappa", "f1"]
      if len(metrics_by_external) == 0:
        return "<h4>External Test</h4><p>N/A</p>"
      header = "<tr><th>dataset</th>" + "".join([f"<th>{c}</th>" for c in columns]) + "</tr>"
      rows = []
      for external_name, metrics in metrics_by_external.items():
        plain = self._to_plain(metrics or {})
        cells = [f"<td>{html.escape(str(external_name))}</td>"]
        for col in columns:
          cells.append(f"<td>{self._render_value_html(plain.get(col, 'N/A'))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
      return (
        "<h4>External Test</h4>"
        "<table class='flat-table'>"
        + header
        + "".join(rows)
        + "</table>"
      )

    epoch_records = _normalize_epoch_records_for_trend(epoch_records)
    if len(epoch_records) == 0:
      epoch_records = _load_epoch_records_from_results()

    test_metrics_plain = self._to_plain(test_metrics or {})
    external_result_files = external_result_files or {}
    external_test_metrics = external_test_metrics or {}
    valid_loss_chart = self._build_valid_loss_chart(epoch_records)
    epoch_metric_chart = self._build_epoch_metric_chart(epoch_records)
    test_figures = {}
    if test_result_file is not None and Path(test_result_file).exists():
      test_figures = self.build_eval_figures(result_file=test_result_file, file_prefix="test_best")

    def _build_metric_cards(items: Dict[str, Any]):
      cards = []
      for key, value in items.items():
        cards.append(
          f"<div class='metric'><div class='label'>{html.escape(str(key))}</div>"
          f"<div class='value'>{self._render_value_html(value)}</div></div>"
        )
      return "".join(cards)

    run_summary_items = {
      "best_valid_epoch": best_valid_epoch,
      "best_valid_loss": best_valid_loss,
      "best_ckpt": str(best_valid_ckpt) if best_valid_ckpt else "N/A",
    }
    inner_test_summary_items = {
      "loss": test_metrics_plain.get("loss", "N/A"),
      "acc": test_metrics_plain.get("acc", "N/A"),
      "auc": test_metrics_plain.get("auc", "N/A"),
      "kappa": test_metrics_plain.get("kappa", "N/A"),
      "f1": test_metrics_plain.get("f1", "N/A"),
    }
    inner_test_summary_table = _render_metric_value_table("Inner Test", inner_test_summary_items)
    external_summary_table = _render_external_summary_table(external_test_metrics)

    trend_blocks = []
    if valid_loss_chart is not None:
      trend_blocks.append("<h4>Valid Loss Trend</h4>" + valid_loss_chart)
    if epoch_metric_chart is not None:
      trend_blocks.append("<h4>Epoch Metrics Trend</h4>" + epoch_metric_chart)

    eval_blocks = []
    for key in ["roc", "pr", "cm"]:
      if key in test_figures:
        eval_blocks.append(f"<h4>{key.upper()}</h4>{test_figures[key]}")
    external_eval_blocks = []
    for external_name, external_result_file in external_result_files.items():
      if not Path(external_result_file).exists():
        continue
      external_figures = self.build_eval_figures(
        result_file=external_result_file,
        file_prefix=f"external_{external_name}_best",
      )
      external_blocks = []
      for key in ["roc", "pr", "cm"]:
        if key in external_figures:
          external_blocks.append(f"<h5>{key.upper()}</h5>{external_figures[key]}")
      metrics_table = self._render_dict_as_table(self._to_plain(external_test_metrics.get(external_name, {})))
      external_eval_blocks.append(
        "<div class='card'>"
        f"<h4>{html.escape(external_name)}</h4>"
        f"{''.join(external_blocks) if len(external_blocks) > 0 else '<p>No figures generated.</p>'}"
        f"<h5>Metrics</h5>{metrics_table}"
        "</div>"
      )

    header = self._render_header(
      title="BREXI Experiment Report",
      subtitle=f"best_epoch={best_valid_epoch} | generated_by=slimai.runner.report",
      signature=self.signature,
    )
    body = (
      f"{header}"
      "<section class='card' id='summary'>"
      "<h3>Summary</h3>"
      "<h4>Run</h4>"
      f"<div class='metric-grid'>{_build_metric_cards(run_summary_items)}</div>"
      f"{inner_test_summary_table}"
      f"{external_summary_table}"
      "</section>"
      f"<section class='card' id='trend'><h3>Trend Analysis</h3>{''.join(trend_blocks) if len(trend_blocks) > 0 else '<p>N/A</p>'}</section>"
      f"<section class='card'><h3>Epoch Metrics Table</h3>{self._render_epoch_table(epoch_records)}</section>"
      f"<section class='card' id='figures'><h3>Inner Test Eval Figures</h3>{''.join(eval_blocks) if len(eval_blocks) > 0 else '<p>No figures generated.</p>'}<h4>Test Metrics</h4>{self._render_dict_as_table(test_metrics_plain)}</section>"
      f"<section class='card'><h3>External Test Eval Figures</h3>{''.join(external_eval_blocks) if len(external_eval_blocks) > 0 else '<p>No external figures generated.</p>'}</section>"
      f"<section class='card' id='dataset'><h3>Dataset Distribution</h3>{self._render_dataset_section()}</section>"
      f"{self._build_conclusion_section(epoch_records=epoch_records, best_valid_epoch=best_valid_epoch, best_valid_loss=best_valid_loss, test_metrics=test_metrics_plain, test_result_file=test_result_file)}"
    )
    report_file = self.work_dir / "report.html"
    self._save_html(report_file, body)
    print_log(f"Saved final report to: {report_file}")
    if not self.enable_sample_analysis_export:
      print_log("Skip sample analysis export by config/env (SAMPLE_ANALYSIS.enable or SLIMAI_EXPORT_SAMPLE_ANALYSIS)")
      return report_file
    try:
      ih_cfg = getattr(self.cfg, "IH_ABMIL_EXPLAIN", {}) or {}
      parent_idx = list(getattr(self.cfg, "SECONDARY_GLOBAL_PARENT_IDX", []) or [])
      bundle_info = write_sample_analysis_bundle(
        work_dir=self.work_dir,
        analysis_result_files=analysis_result_files or ({"test": test_result_file} if test_result_file else {}),
        external_result_files=external_result_files,
        class_names=self.display_class_names,
        secondary_class_names=self.display_secondary_class_names,
        dataset_info=self.dataset_info,
        external_dataset_info=self.external_dataset_info,
        ih_abmil_explain=dict(ih_cfg) if isinstance(ih_cfg, dict) else None,
        secondary_global_parent_idx=parent_idx,
      )
      print_log(
        "Saved sample analysis bundle to: {} (rows={}, json_rows={})".format(
          bundle_info.get("xlsx_file", ""),
          bundle_info.get("row_count", 0),
          bundle_info.get("json_row_count", 0),
        )
      )
    except Exception as exc:
      print_log(f"Failed to export sample analysis bundle: {exc}", level="WARNING")
    return report_file

  def _write_main_report_dashboard(
    self,
    *,
    best_valid_epoch: Optional[int],
    best_valid_loss: Optional[float],
    best_valid_ckpt: Optional[Path],
    task_payloads: List[Dict[str, Any]],
  ) -> str:
    def _render_core_metrics_table(metrics_by_split: Dict[str, Dict[str, Any]]) -> str:
      keys = ["acc", "auc", "kappa", "f1"]
      splits = [s for s in ["train", "valid", "test"] if s in metrics_by_split]
      if len(splits) == 0:
        return "<p>N/A</p>"
      header = "<tr><th>metric</th>" + "".join(f"<th>{html.escape(s)}</th>" for s in splits) + "</tr>"
      rows = []
      for key in keys:
        cells = [f"<td>{self._render_value_html(metrics_by_split[s].get(key, 'N/A'))}</td>" for s in splits]
        rows.append(f"<tr><th>{html.escape(key)}</th>{''.join(cells)}</tr>")
      return (
        "<div class='table-scroll-y'><table class='flat-table compare-table'>"
        + header + "".join(rows) + "</table></div>"
      )

    header = self._render_header(
      title="BREXI Experiment Dashboard",
      subtitle=f"best_epoch={best_valid_epoch} | generated_by=slimai.runner.report",
      signature=self.signature,
    )
    run_summary = dict(
      best_valid_epoch=best_valid_epoch,
      best_valid_loss=best_valid_loss,
      best_ckpt=(str(best_valid_ckpt) if best_valid_ckpt else "N/A"),
    )
    sections = [
      f"{header}",
      "<section class='card'><h3>Run Summary</h3>",
      self._render_dict_as_table(run_summary),
      "</section>",
    ]
    for payload in task_payloads:
      task_name = payload["task_name"]
      report_file = payload["report_file"]
      sections.append(f"<section class='card' id='{html.escape(task_name)}'>")
      sections.append(f"<h3>{html.escape(task_name.title())}</h3>")
      sections.append(
        f"<p><a href='{html.escape(report_file.name)}'>Open full {html.escape(task_name)} report</a></p>"
      )
      sections.append("<h4>Core Metrics</h4>")
      sections.append(_render_core_metrics_table(payload.get("summary_metrics_by_split", {})))
      external_metrics = payload.get("external_summary_metrics", {})
      if len(external_metrics) > 0:
        sections.append("<h4>External Metrics</h4>")
        ext_rows = []
        for ext_name, metrics in external_metrics.items():
          ext_rows.append(
            "<tr>"
            f"<th>{html.escape(ext_name)}</th>"
            f"<td>{self._render_value_html(metrics.get('acc', 'N/A'))}</td>"
            f"<td>{self._render_value_html(metrics.get('auc', 'N/A'))}</td>"
            f"<td>{self._render_value_html(metrics.get('kappa', 'N/A'))}</td>"
            f"<td>{self._render_value_html(metrics.get('f1', 'N/A'))}</td>"
            "</tr>"
          )
        sections.append(
          "<table class='flat-table compare-table'>"
          "<tr><th>dataset</th><th>acc</th><th>auc</th><th>kappa</th><th>f1</th></tr>"
          + "".join(ext_rows)
          + "</table>"
        )
      if payload.get("inner_cm_html"):
        sections.append("<h4>Inner Test Confusion Matrix</h4>" + payload["inner_cm_html"])
      for ext_name, cm_html in (payload.get("external_cm_html") or {}).items():
        sections.append(f"<h4>External CM — {html.escape(ext_name)}</h4>{cm_html}")
      sections.append("</section>")
    return "".join(sections)

  def _write_final_report_multitask(
    self,
    *,
    epoch_records: List[Dict[str, Any]],
    best_valid_epoch: Optional[int],
    best_valid_loss: Optional[float],
    best_valid_ckpt: Optional[Path],
    analysis_result_files: Dict[str, Path],
    analysis_metrics: Dict[str, Dict[str, Any]],
    external_result_files: Dict[str, Path],
    external_test_metrics: Dict[str, Dict[str, Any]],
  ):
    def _render_split_compare_table(metrics_by_split: Dict[str, Dict[str, Any]]):
      split_order = ["train", "valid", "test"]
      split_title_map = {
        "train": "Train",
        "valid": "Inner Valid",
        "test": "Inner Test（全量）",
      }
      available_splits = [s for s in split_order if isinstance(metrics_by_split.get(s, None), dict) and len(metrics_by_split.get(s, {})) > 0]
      if len(available_splits) == 0:
        return "<p>N/A</p>"
      preferred_rows = [
        "loss", "acc", "auc", "kappa", "f1",
        "precision_micro", "recall_micro", "f1_micro",
        "f1_macro_valid",
      ]
      keys_union = []
      seen = set()
      for key in preferred_rows:
        for split_name in available_splits:
          if key in metrics_by_split[split_name]:
            keys_union.append(key)
            seen.add(key)
            break
      for split_name in available_splits:
        for key in metrics_by_split[split_name].keys():
          if key in seen:
            continue
          keys_union.append(key)
          seen.add(key)
      head_cells = "".join([f"<th>{html.escape(split_title_map.get(s, s.title()))}</th>" for s in available_splits])
      rows = []
      for metric_key in keys_union:
        value_cells = []
        for split_name in available_splits:
          value = metrics_by_split[split_name].get(metric_key, "N/A")
          value_cells.append(f"<td>{self._render_value_html(value)}</td>")
        rows.append(
          "<tr>"
          f"<th>{html.escape(metric_key)}</th>"
          + "".join(value_cells)
          + "</tr>"
        )
      return (
        "<div class='table-scroll-y'>"
        "<table class='flat-table compare-table'>"
        f"<tr><th>metric</th>{head_cells}</tr>"
        + "".join(rows)
        + "</table>"
        "</div>"
      )

    def _render_external_summary_table(metrics_by_external: Dict[str, Dict[str, Any]]):
      columns = ["loss", "acc", "auc", "kappa", "f1"]
      if len(metrics_by_external) == 0:
        return "<p>N/A</p>"
      header = "<tr><th>dataset</th>" + "".join([f"<th>{c}</th>" for c in columns]) + "</tr>"
      rows = []
      for external_name, metrics in metrics_by_external.items():
        plain = self._to_plain(metrics or {})
        cells = [f"<td>{html.escape(str(external_name))}</td>"]
        for col in columns:
          cells.append(f"<td>{self._render_value_html(plain.get(col, 'N/A'))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
      return (
        "<div class='table-scroll-y'>"
        "<table class='flat-table compare-table'>"
        + header
        + "".join(rows)
        + "</table>"
        "</div>"
      )

    task_defs = [
      dict(name="primary", prefix="label_", task_key="label", class_names=self.display_class_names),
      dict(name="marginal", prefix="label_secondary_", task_key="label_secondary", class_names=self.display_secondary_class_names),
      dict(name="conditional", prefix="label_secondary_conditional_", task_key="label_secondary_conditional", class_names=self.display_secondary_class_names),
    ]

    def _pick_prefixed(metrics: Dict[str, Any], prefix: str):
      plain = self._to_plain(metrics or {})
      return {
        key[len(prefix):]: value
        for key, value in plain.items()
        if key.startswith(prefix)
      }

    report_files = {}
    main_task_payloads = []
    for task in task_defs:
      task_name = task["name"]
      prefix = task["prefix"]
      task_key = task["task_key"]
      class_names = task["class_names"]
      eval_blocks = []
      inner_test_by_center_summary = ""
      summary_metrics_by_split: Dict[str, Dict[str, Any]] = {}
      split_title_map = {
        "train": "Train",
        "valid": "Inner Valid",
        "test": "Inner Test",
      }
      include_conditional = False
      for split_name in ["train", "valid", "test"]:
        result_file = analysis_result_files.get(split_name, None)
        metric_dict = _pick_prefixed(analysis_metrics.get(split_name, {}), prefix)
        if len(metric_dict) == 0:
          continue
        split_display_name = split_title_map.get(split_name, split_name.title())
        if len(metric_dict) > 0:
          summary_metrics_by_split[split_name] = metric_dict
        if split_name == "test":
          inner_test_block, inner_test_by_center_summary = self._build_inner_test_eval_section(
            task_name=task_name,
            task_key=task_key,
            class_names=class_names,
            result_file=(Path(result_file) if result_file is not None else None),
            full_metrics=metric_dict,
            include_conditional=include_conditional,
          )
          eval_blocks.append(inner_test_block)
          continue
        if result_file is None:
          continue
        figures = self.build_eval_figures(
          result_file=Path(result_file),
          file_prefix=f"{task_name}_{split_name}",
          task_key=task_key,
          class_names=class_names,
        )
        fig_html = "".join([f"<h5>{k.upper()}</h5>{v}" for k, v in figures.items()])
        eval_blocks.append(
          "<div class='card'>"
          f"<h4>{html.escape(split_display_name)} Figures</h4>"
          f"{fig_html if fig_html != '' else '<p>No figures generated.</p>'}"
          "</div>"
        )

      external_blocks = []
      external_summary_metrics: Dict[str, Dict[str, Any]] = {}
      for external_name, external_result_file in external_result_files.items():
        metric_dict = _pick_prefixed(external_test_metrics.get(external_name, {}), prefix)
        external_summary_metrics[str(external_name)] = metric_dict
        if len(metric_dict) == 0:
          external_blocks.append(
            "<div class='card'>"
            f"<h4>{html.escape(external_name)}</h4>"
            "<p>Skip this task because labels are missing.</p>"
            "</div>"
          )
          continue
        figures = self.build_eval_figures(
          result_file=Path(external_result_file),
          file_prefix=f"{task_name}_external_{external_name}",
          task_key=task_key,
          class_names=class_names,
        )
        fig_html = "".join([f"<h5>{k.upper()}</h5>{v}" for k, v in figures.items()])
        external_blocks.append(
          "<div class='card'>"
          f"<h4>{html.escape(external_name)}</h4>"
          f"{self._render_dict_as_table(metric_dict)}"
          f"{fig_html if fig_html != '' else '<p>No figures generated.</p>'}"
          "</div>"
        )

      valid_loss_chart = self._build_valid_loss_chart(epoch_records)
      metric_chart = self._build_prefixed_epoch_metric_chart(
        epoch_records=epoch_records,
        metric_prefix=prefix,
        title=f"Epoch Metrics Trend ({task_name})",
      )
      trend_blocks = []
      if valid_loss_chart is not None:
        trend_blocks.append("<h4>Valid Loss Trend</h4>" + valid_loss_chart)
      if metric_chart is not None:
        trend_blocks.append(f"<h4>{html.escape(task_name)} Metric Trend</h4>" + metric_chart)

      header = self._render_header(
        title=f"BREXI Experiment Report ({task_name})",
        subtitle=f"best_epoch={best_valid_epoch} | generated_by=slimai.runner.report",
        signature=self.signature,
      )
      leakage_warning = (
        "<section class='card'>"
        "<h3>Data Leakage Warning</h3>"
        "<p>Current split is row-level and may contain patient-level leakage. "
        "Metrics are for analysis and should not be treated as unbiased generalization estimates.</p>"
        "</section>"
      )
      run_summary = dict(
        best_valid_epoch=best_valid_epoch,
        best_valid_loss=best_valid_loss,
        best_ckpt=(str(best_valid_ckpt) if best_valid_ckpt else "N/A"),
      )
      body = (
        f"{header}"
        "<section class='card' id='summary'><h3>Summary</h3>"
        "<h4>Run</h4>"
        f"{self._render_dict_as_table(run_summary)}"
        "<h4>Train / Inner Valid / Inner Test</h4>"
        f"{_render_split_compare_table(summary_metrics_by_split)}"
        f"{inner_test_by_center_summary}"
        "<h4>External Test</h4>"
        f"{_render_external_summary_table(external_summary_metrics)}"
        "</section>"
        f"{leakage_warning}"
        f"<section class='card' id='trend'><h3>Trend Analysis</h3>{''.join(trend_blocks) if len(trend_blocks) > 0 else '<p>N/A</p>'}</section>"
        f"<section class='card'><h3>Epoch Metrics Table</h3>{self._render_epoch_table(epoch_records)}</section>"
        "<section class='card' id='figures'><h3>Metrics Analysis</h3>"
        f"{''.join(eval_blocks) if len(eval_blocks) > 0 else '<p>No figures generated.</p>'}"
        "</section>"
        "<section class='card'><h3>External Test Eval Figures</h3>"
        f"{''.join(external_blocks) if len(external_blocks) > 0 else '<p>No external outputs.</p>'}"
        "</section>"
        f"<section class='card' id='dataset'><h3>Dataset Distribution</h3>{self._render_dataset_section()}</section>"
      )
      report_file = self.work_dir / f"report_{task_name}.html"
      self._save_html(report_file, body)
      report_files[task_name] = report_file

      inner_cm_html = ""
      test_result_file = analysis_result_files.get("test", None)
      if test_result_file is not None and Path(test_result_file).exists():
        test_figures = self.build_eval_figures(
          result_file=Path(test_result_file),
          file_prefix=f"main_{task_name}_test",
          task_key=task_key,
          class_names=class_names,
        )
        inner_cm_html = test_figures.get("cm", "")
      external_cm_html = {}
      for external_name, external_result_file in external_result_files.items():
        if not Path(external_result_file).exists():
          continue
        ext_figures = self.build_eval_figures(
          result_file=Path(external_result_file),
          file_prefix=f"main_{task_name}_external_{external_name}",
          task_key=task_key,
          class_names=class_names,
        )
        if ext_figures.get("cm"):
          external_cm_html[str(external_name)] = ext_figures["cm"]
      main_task_payloads.append(dict(
        task_name=task_name,
        report_file=report_file,
        summary_metrics_by_split=summary_metrics_by_split,
        external_summary_metrics=external_summary_metrics,
        inner_cm_html=inner_cm_html,
        external_cm_html=external_cm_html,
      ))

    main_body = self._write_main_report_dashboard(
      best_valid_epoch=best_valid_epoch,
      best_valid_loss=best_valid_loss,
      best_valid_ckpt=best_valid_ckpt,
      task_payloads=main_task_payloads,
    )
    main_file = self.work_dir / "main.html"
    self._save_html(main_file, main_body)
    print_log(f"Saved main report to: {main_file}")
    if not self.enable_sample_analysis_export:
      print_log("Skip sample analysis export by config/env (SAMPLE_ANALYSIS.enable or SLIMAI_EXPORT_SAMPLE_ANALYSIS)")
      return main_file
    try:
      ih_cfg = getattr(self.cfg, "IH_ABMIL_EXPLAIN", {}) or {}
      parent_idx = list(getattr(self.cfg, "SECONDARY_GLOBAL_PARENT_IDX", []) or [])
      bundle_info = write_sample_analysis_bundle(
        work_dir=self.work_dir,
        analysis_result_files=analysis_result_files,
        external_result_files=external_result_files,
        class_names=self.display_class_names,
        secondary_class_names=self.display_secondary_class_names,
        dataset_info=self.dataset_info,
        external_dataset_info=self.external_dataset_info,
        ih_abmil_explain=dict(ih_cfg) if isinstance(ih_cfg, dict) else None,
        secondary_global_parent_idx=parent_idx,
      )
      print_log(
        "Saved sample analysis bundle to: {} (rows={}, json_rows={})".format(
          bundle_info.get("xlsx_file", ""),
          bundle_info.get("row_count", 0),
          bundle_info.get("json_row_count", 0),
        )
      )
    except Exception as exc:
      print_log(f"Failed to export sample analysis bundle: {exc}", level="WARNING")
    return main_file