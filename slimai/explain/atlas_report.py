"""Render Atlas hot_regions summary for HTML reports."""
from __future__ import annotations

import html
from typing import Any, Dict, List


ATLAS_DISCLAIMER = (
  "区域标签为 PatchPath 弱监督伪标签，仅供空间提示，"
  "不能替代切片级诊断结论；请以 BagPath 报告为准并由病理医生复核。"
)


def render_hot_regions_table(regions: List[Dict[str, Any]]) -> str:
  if not regions:
    return "<p>无 Atlas 热点区域。</p>"
  rows = []
  for region in regions:
    if not isinstance(region, dict):
      continue
    score_text = f"{float(region.get('region_score', 0)):.0%}"
    rows.append(
      "<tr>"
      f"<td>{html.escape(str(region.get('region_id', '')))}</td>"
      f"<td>{html.escape(str(region.get('label_secondary', '')))}</td>"
      f"<td>{html.escape(str(region.get('label_primary', '')))}</td>"
      f"<td>{html.escape(score_text)}</td>"
      f"<td>{html.escape(str(region.get('patch_count', '')))}</td>"
      f"<td>{'是' if region.get('heterogeneity') else '否'}</td>"
      "</tr>"
    )
  if not rows:
    return "<p>无 Atlas 热点区域。</p>"
  return (
    "<table class='atlas-regions'>"
    "<thead><tr>"
    "<th>区域</th><th>二级</th><th>一级</th><th>得分</th><th>patch数</th><th>异质性</th>"
    "</tr></thead>"
    f"<tbody>{''.join(rows)}</tbody></table>"
  )


def render_atlas_report_section(
  regions: List[Dict[str, Any]],
  *,
  title: str = "IH-ABMIL Atlas 区域摘要",
) -> str:
  return (
    f"<section class='ih-abmil-atlas'><h3>{html.escape(title)}</h3>"
    f"<p class='disclaimer'>{html.escape(ATLAS_DISCLAIMER)}</p>"
    f"{render_hot_regions_table(regions)}"
    "</section>"
  )
