"""Five-dimension Markdown & JSON diagnostic report generator for Gal-Context-Bench v1.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gal_bench.scoring.metrics import DEPTH_BUCKETS, compute_window_decay


def _ascii_bar(val: float, width: int = 20) -> str:
    filled = int(round(max(0.0, min(100.0, val)) / 100.0 * width))
    return "█" * filled + "░" * (width - filled)


def generate_markdown_report(
    model_name: str,
    suite_results: dict[str, dict[str, Any]],
    rag_comparison: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render a complete 5-dimension Gal-Context-Bench v1.0 Markdown diagnostic report."""
    lines: list[str] = [
        f"# Gal-Context-Bench v1.0 评测报告 — `{model_name}`",
        "",
        "## 1. 各套件综合得分与忠实度门控总览",
        "",
        "| 套件 | $S_{\\text{raw}}$ | T1 溯源 (20%) | T2 隔离 (20%) | T3 伏笔 (15%) | T4 反事实 (15%) | T5 汉化 (30%) | $\\alpha_{\\text{cf}}$ | 扣分 $P$ | **$S_{\\text{final}}$** |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sid, res in suite_results.items():
        ts = res["track_scores"]
        lines.append(
            f"| `{sid}` | {res['s_raw']:.2f} | {ts['T1_exact_retrieval']:.1f} | "
            f"{ts['T2_state_isolation']:.1f} | {ts['T3_long_range_foreshadowing']:.1f} | "
            f"{ts['T4_counterfactual_faithfulness']:.1f} | {ts['T5_context_localization']:.1f} | "
            f"{res['alpha_cf']:.3f} | -{res['penalty_p']:.1f} | **{res['s_final']:.2f}** |"
        )

    # Dimension 1: Five-bucket depth curve
    lines.extend(["", "## 2. 诊断维度一：五桶深度热力曲线（Lost-in-the-Middle）", ""])
    for sid, res in suite_results.items():
        dc = res["diagnostics"]["depth_curve"]
        lines.append(f"### `{sid}`")
        lines.append("```text")
        for b in DEPTH_BUCKETS:
            v = dc.get(b, 0.0)
            lines.append(f"  {b:7s} | {_ascii_bar(v)} | {v:6.2f}")
        lines.append("```")

    # Dimension 2: Window Decay Rate D (Regime A vs Regime B)
    lines.extend(["", "## 3. 诊断维度二：窗口衰减率 $D$（赛制 A vs 赛制 B）", ""])
    if "mahoyo" in suite_results:
        s_a = suite_results["mahoyo"]["s_final"]
        lines.append("| 赛制 B 套件 | 赛制 A (`mahoyo`) 分 | 赛制 B 分 | 窗口衰减率 $D$ | 评级 |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for sid, res in suite_results.items():
            if sid == "mahoyo":
                continue
            d = compute_window_decay(s_a, res["s_final"])
            grade = "优秀 (<10%)" if d < 10.0 else ("轻中度衰减 (10–25%)" if d <= 25.0 else "明显虚标 (>25%)")
            lines.append(f"| `{sid}` | {s_a:.2f} | {res['s_final']:.2f} | {d:.2f}% | {grade} |")
    else:
        lines.append("_未包含赛制 A (`mahoyo`) 对照，暂无法计算窗口衰减率 $D$。_")

    # Dimension 3: Anti-RAG Scissor Gap
    lines.extend(["", "## 4. 诊断维度三：反 RAG 剪刀差（原生 4M vs 1M-RAG / 1M-Tail / 1M-Summary）", ""])
    if rag_comparison:
        lines.append("| 套件 | 原生全量分 | 1M-RAG 分 | **反 RAG 剪刀差** | 1M-Tail 分 | 1M-Summary 分 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for sid, comp in rag_comparison.items():
            nat = comp.get("native", 0.0)
            rag = comp.get("1m_rag", 0.0)
            tail = comp.get("1m_tail", 0.0)
            summ = comp.get("1m_summary", 0.0)
            lines.append(f"| `{sid}` | {nat:.2f} | {rag:.2f} | **+{nat - rag:.2f}** | {tail:.2f} | {summ:.2f} |")
    else:
        lines.append("_尚未运行 `1m_rag` 对照基线；使用 `--regime-mode 1m_rag` 运行后将自动输出剪刀差。_")

    # Dimension 4: Localization Net Win-Rate & G_norm
    lines.extend(["", "## 5. 诊断维度四：汉化实战净胜率 $\\Delta_{\\text{loc}}$ 与归一化增益 $G_{\\text{norm}}$", ""])
    lines.append("| 套件 | T2 $G_{\\text{norm}}$ | T3 $G_{\\text{norm}}$ | T5 $G_{\\text{norm}}$ | 串戏率 | 记忆覆写率 | $\\Delta_{\\text{loc}}$ 胜率 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sid, res in suite_results.items():
        gn = res["g_norm"]
        dg = res["diagnostics"]
        dloc = f"{dg['delta_loc_win_rate_pct']:.1f}%" if dg["delta_loc_win_rate_pct"] is not None else "N/A"
        lines.append(
            f"| `{sid}` | {gn['T2_state_isolation']:.1f}% | {gn['T3_long_range_foreshadowing']:.1f}% | "
            f"{gn['T5_context_localization']:.1f}% | {dg['cross_contamination_rate_pct']:.1f}% | "
            f"{dg['memory_override_rate_pct']:.1f}% | {dloc} |"
        )

    # Dimension 5: Engineering Efficiency
    lines.extend(["", "## 6. 诊断维度五：工程效能指标（成本、缓存命中率与 TTFT）", ""])
    lines.append("| 套件 | 总成本 (USD) | 缓存命中率 | 单位有效分成本 (USD/10分) | P50 TTFT (ms) | P95 TTFT (ms) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for sid, res in suite_results.items():
        eng = res["diagnostics"]["engineering"]
        lines.append(
            f"| `{sid}` | USD {eng['total_usd']:.4f} | {eng['cache_hit_rate_pct']:.1f}% | "
            f"USD {eng['usd_per_10_effective_pts']:.4f} | {eng['p50_ttft_ms']:.1f} | {eng['p95_ttft_ms']:.1f} |"
        )

    return "\n".join(lines) + "\n"


def save_report(
    out_dir: Path,
    model_name: str,
    suite_results: dict[str, dict[str, Any]],
    rag_comparison: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "report.md"
    json_path = out_dir / "report.json"
    md_text = generate_markdown_report(model_name, suite_results, rag_comparison)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "suites": suite_results,
                "rag_comparison": rag_comparison or {},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return md_path, json_path
