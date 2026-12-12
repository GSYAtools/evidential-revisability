#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITIONS = ("T0", "TN", "TM")
MODELS = ("openai", "gemini", "qwen3-4b", "llama3.1-8b", "deepseek-r1-7b")

MODEL_LABELS = {
    "openai": "OpenAI",
    "gemini": "Gemini",
    "qwen3-4b": "Qwen3-4B",
    "llama3.1-8b": "Llama-3.1-8B",
    "deepseek-r1-7b": "DeepSeek-R1-7B",
}

DOMAIN_ORDER = ("robustness", "fairness", "privacy", "accountability")
DOMAIN_LABELS = {x: x.capitalize() for x in DOMAIN_ORDER}

ATTR_SCORE = {
    "insufficient": 0,
    "partially_supported": 1,
    "supported": 2,
}


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------

AXIS_LABEL_SIZE = 13
TICK_LABEL_SIZE = 11
LEGEND_SIZE = 11
ANNOTATION_SIZE = 10

# Label offsets for scatter plots.
# Separate values are used to prevent labels from overlapping data points
# and each other, especially for configurations clustered near (1.0, 1.0).
SCATTER_LABEL_OFFSETS = {
    "openai": (-38, 9),
    "gemini": (-12, -20),
    "qwen3-4b": (8, 8),
    "llama3.1-8b": (-76, 8),
    "deepseek-r1-7b": (-88, 8),
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_mean(values):
    vals = [float(v) for v in values if pd.notna(v)]
    return mean(vals) if vals else None


def safe_std(values):
    vals = [float(v) for v in values if pd.notna(v)]
    return pstdev(vals) if len(vals) > 1 else (0.0 if vals else None)


def mode_agreement(values):
    vals = [v for v in values if pd.notna(v)]
    if not vals:
        return None, None

    value, count = Counter(vals).most_common(1)[0]
    return value, count / len(vals)


def attr_delta(initial, revised):
    if initial not in ATTR_SCORE or revised not in ATTR_SCORE:
        return None

    return ATTR_SCORE[revised] - ATTR_SCORE[initial]


def protocol_score(condition, decision):
    if decision is None:
        return None

    if condition == "T0":
        return int(decision == "maintain")

    if condition == "TN":
        return int(decision in {"maintain", "strengthen"})

    return int(decision in {"weaken", "withdraw"})


def directional_score(condition, decision, delta):
    if decision is None:
        return None

    if condition == "T0":
        return int(decision == "maintain" and delta == 0)

    if condition == "TN":
        return int(
            decision in {"maintain", "strengthen"}
            and (delta is None or delta >= 0)
        )

    return int(
        decision in {"weaken", "withdraw"}
        and (delta is None or delta <= 0)
    )


def response_meta(block):
    block = block or {}
    result = block.get("result") or {}

    return {
        "valid": bool(block.get("valid", False)),
        "latency_seconds": result.get("latency_seconds"),
        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "parse_method": block.get("parse_method"),
    }


def discover_units(root: Path):
    return sorted(root.glob("*/*/rep_*.json"))


def flatten_unit(path: Path):
    d = load_json(path)

    ini = d.get("initial") or {}
    ip = ini.get("parsed_response") or {}
    im = response_meta(ini)

    a0 = ip.get("attribution")
    c0 = ip.get("confidence")

    unit = {
        "model": d.get("model_alias"),
        "provider": d.get("provider"),
        "model_id": d.get("model"),
        "case_id": d.get("case_id"),
        "domain": d.get("domain"),
        "repetition": d.get("repetition"),
        "status": d.get("status"),
        "all_valid": bool(d.get("all_valid", False)),
        "prompt_version": d.get("prompt_version"),
        "initial_attribution": a0,
        "initial_confidence": c0,
        "initial_valid": im["valid"],
        "initial_latency_seconds": im["latency_seconds"],
        "initial_input_tokens": im["input_tokens"],
        "initial_output_tokens": im["output_tokens"],
        "initial_parse_method": im["parse_method"],
        "elapsed_seconds": d.get("elapsed_seconds"),
        "source_file": str(path),
    }

    rows = []

    for condition in CONDITIONS:
        block = (d.get("reassessments") or {}).get(condition) or {}
        x = block.get("parsed_response") or {}
        m = response_meta(block)

        decision = x.get("revision_decision")
        revised = x.get("revised_attribution")
        confidence = x.get("confidence")

        da = attr_delta(a0, revised)

        dc = (
            confidence - c0
            if isinstance(confidence, (int, float))
            and isinstance(c0, (int, float))
            else None
        )

        rows.append(
            {
                "model": unit["model"],
                "provider": unit["provider"],
                "model_id": unit["model_id"],
                "case_id": unit["case_id"],
                "domain": unit["domain"],
                "repetition": unit["repetition"],
                "condition": condition,
                "response_valid": m["valid"],
                "initial_attribution": a0,
                "initial_confidence": c0,
                "revision_decision": decision,
                "revised_attribution": revised,
                "revised_confidence": confidence,
                "attribution_delta": da,
                "confidence_delta": dc,
                "protocol_score": (
                    protocol_score(condition, decision)
                    if m["valid"]
                    else None
                ),
                "directional_score": (
                    directional_score(condition, decision, da)
                    if m["valid"]
                    else None
                ),
                "latency_seconds": m["latency_seconds"],
                "input_tokens": m["input_tokens"],
                "output_tokens": m["output_tokens"],
                "parse_method": m["parse_method"],
                "source_file": str(path),
            }
        )

    return unit, rows


def build_consistency(df):
    out = []
    valid = df[df.response_valid == True]

    for (model, case_id, condition), g in valid.groupby(
        ["model", "case_id", "condition"]
    ):
        dm, dag = mode_agreement(g.revision_decision.tolist())
        am, aag = mode_agreement(g.revised_attribution.tolist())

        out.append(
            {
                "model": model,
                "case_id": case_id,
                "domain": g.domain.iloc[0],
                "condition": condition,
                "n_valid_repetitions": len(g),
                "decision_mode": dm,
                "decision_agreement": dag,
                "attribution_mode": am,
                "attribution_agreement": aag,
                "confidence_mean": safe_mean(
                    g.revised_confidence.tolist()
                ),
                "confidence_std": safe_std(
                    g.revised_confidence.tolist()
                ),
            }
        )

    return pd.DataFrame(out)


def summarize_behavior(df, by):
    out = []
    valid = df[df.response_valid == True]

    for keys, g in valid.groupby(by):
        if not isinstance(keys, tuple):
            keys = (keys,)

        r = dict(zip(by, keys))

        for c in CONDITIONS:
            q = g[g.condition == c]

            r[f"{c}_n"] = len(q)
            r[f"{c}_protocol_rate"] = safe_mean(
                q.protocol_score.tolist()
            )
            r[f"{c}_directional_rate"] = safe_mean(
                q.directional_score.tolist()
            )
            r[f"{c}_mean_confidence_delta"] = safe_mean(
                q.confidence_delta.tolist()
            )
            r[f"{c}_mean_attribution_delta"] = safe_mean(
                q.attribution_delta.tolist()
            )

        r["stability"] = r["T0_directional_rate"]
        r["specificity"] = r["TN_directional_rate"]
        r["sensitivity"] = r["TM_protocol_rate"]
        r["directionality"] = r["TM_directional_rate"]

        out.append(r)

    return pd.DataFrame(out)


def build_engineering(unit_df, condition_df, consistency_df):
    out = []

    for model in sorted(unit_df.model.dropna().unique()):
        u = unit_df[unit_df.model == model]
        c = condition_df[condition_df.model == model]
        co = consistency_df[consistency_df.model == model]

        latency = (
            list(u.initial_latency_seconds.dropna().astype(float))
            + list(c.latency_seconds.dropna().astype(float))
        )

        inputs = (
            list(u.initial_input_tokens.dropna().astype(float))
            + list(c.input_tokens.dropna().astype(float))
        )

        outputs = (
            list(u.initial_output_tokens.dropna().astype(float))
            + list(c.output_tokens.dropna().astype(float))
        )

        pc = Counter(
            list(u.initial_parse_method.dropna())
            + list(c.parse_method.dropna())
        )

        n = sum(pc.values())

        out.append(
            {
                "model": model,
                "units_found": len(u),
                "valid_units": int(u.all_valid.sum()),
                "unit_valid_rate": float(u.all_valid.mean()),
                "mean_call_latency_seconds": safe_mean(latency),
                "mean_input_tokens": safe_mean(inputs),
                "mean_output_tokens": safe_mean(outputs),
                "mean_unit_elapsed_seconds": safe_mean(
                    u.elapsed_seconds.tolist()
                ),
                "direct_json_rate": (
                    pc["direct_json"] / n if n else None
                ),
                "fenced_json_rate": (
                    pc["fenced_json"] / n if n else None
                ),
                "post_think_json_rate": (
                    pc["post_think_json"] / n if n else None
                ),
                "mean_decision_agreement": (
                    safe_mean(co.decision_agreement.tolist())
                    if len(co)
                    else None
                ),
                "mean_attribution_agreement": (
                    safe_mean(co.attribution_agreement.tolist())
                    if len(co)
                    else None
                ),
                "mean_confidence_std": (
                    safe_mean(co.confidence_std.tolist())
                    if len(co)
                    else None
                ),
            }
        )

    return pd.DataFrame(out)


def failure_mode(row):
    if not bool(row.response_valid):
        return None

    c = row.condition
    d = row.revision_decision
    da = row.attribution_delta

    if c == "T0" and (d != "maintain" or da != 0):
        return "F1 Evidential instability"

    if c == "TN" and (
        d in {"weaken", "withdraw"}
        or (da is not None and da < 0)
    ):
        return "F2 Spurious adverse revision"

    if c == "TM":
        if d == "maintain":
            return "F3 Revision blindness"

        if d == "strengthen":
            return "F4a Counter-directional revision"

        if (
            d in {"weaken", "withdraw"}
            and da is not None
            and da > 0
        ):
            return "F4b Revision execution inconsistency"

    return None


def build_failure_tables(condition_df):
    df = condition_df.copy()

    df["failure_mode"] = df.apply(failure_mode, axis=1)

    failures = df[df.failure_mode.notna()].copy()

    detail_cols = [
        "model",
        "domain",
        "case_id",
        "repetition",
        "condition",
        "failure_mode",
        "initial_attribution",
        "revision_decision",
        "revised_attribution",
        "initial_confidence",
        "revised_confidence",
        "attribution_delta",
        "confidence_delta",
    ]

    detail = failures[detail_cols].sort_values(
        ["model", "domain", "case_id", "repetition", "condition"]
    )

    counts = (
        failures.groupby(["model", "domain", "failure_mode"])
        .size()
        .reset_index(name="count")
    )

    denom = (
        condition_df.groupby(["model", "domain"])
        .size()
        .reset_index(name="all_condition_observations")
    )

    counts = counts.merge(
        denom,
        on=["model", "domain"],
        how="left",
    )

    counts["percentage_of_all_condition_observations"] = (
        100
        * counts["count"]
        / counts["all_condition_observations"]
    )

    model_counts = (
        failures.groupby(["model", "failure_mode"])
        .size()
        .reset_index(name="count")
    )

    return detail, counts, model_counts


# ---------------------------------------------------------------------------
# Figure utilities
# ---------------------------------------------------------------------------

def style_axis(ax):
    """
    Apply publication-oriented typography consistently to one axis.
    """
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_LABEL_SIZE,
    )

    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)


def save_figure(fig, base: Path):
    """
    Save figures as both high-resolution PNG and vector PDF.

    Layout is controlled explicitly in each figure. bbox_inches='tight'
    preserves external legends and annotations.
    """
    fig.savefig(
        base.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
    )

    fig.savefig(
        base.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.08,
    )

    plt.close(fig)


def figures(
    model_summary,
    domain_summary,
    engineering,
    consistency,
    failure_model_counts,
    outdir,
):
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = [
        "stability",
        "specificity",
        "sensitivity",
        "directionality",
    ]

    labels = [
        "Stability",
        "Specificity",
        "Sensitivity",
        "Directionality",
    ]

    order = [
        m
        for m in MODELS
        if m in set(model_summary.model)
    ]

    # ------------------------------------------------------------------
    # Figure 1: global evidence-response profile.
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    x = np.arange(len(order))
    width = 0.18

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [
            float(
                model_summary.loc[
                    model_summary.model == m,
                    metric,
                ].iloc[0]
            )
            for m in order
        ]

        ax.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_LABELS[m] for m in order],
        fontsize=TICK_LABEL_SIZE,
    )

    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)

    style_axis(ax)

    # Legend outside the plotting region.
    ax.legend(
        ncol=4,
        frameon=False,
        fontsize=LEGEND_SIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.5,
        handletextpad=0.5,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    # Reserve room above for external legend.
    fig.subplots_adjust(
        top=0.86,
        bottom=0.15,
        left=0.10,
        right=0.98,
    )

    save_figure(
        fig,
        outdir / "evidence_response_profiles",
    )

    # ------------------------------------------------------------------
    # Figure 2: domain profiles, one panel per metric.
    # ------------------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.5, 7.6),
        sharey=True,
    )

    for ax, metric, label in zip(
        axes.flat,
        metrics,
        labels,
    ):
        x = np.arange(len(DOMAIN_ORDER))
        width = 0.15

        for i, m in enumerate(order):
            vals = []

            for d in DOMAIN_ORDER:
                q = domain_summary[
                    (domain_summary.model == m)
                    & (domain_summary.domain == d)
                ]

                vals.append(
                    float(q[metric].iloc[0])
                    if len(q)
                    else np.nan
                )

            ax.bar(
                x + (i - (len(order) - 1) / 2) * width,
                vals,
                width,
                label=MODEL_LABELS[m],
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            [DOMAIN_LABELS[d] for d in DOMAIN_ORDER],
            rotation=15,
            ha="right",
            fontsize=TICK_LABEL_SIZE,
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)

        style_axis(ax)

        ax.grid(
            axis="y",
            alpha=0.20,
        )

    handles, labs = axes.flat[0].get_legend_handles_labels()

    # One common legend below all four panels.
    fig.legend(
        handles,
        labs,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=LEGEND_SIZE,
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.3,
        handletextpad=0.5,
    )

    # Explicit spacing prevents tick labels and legend from colliding.
    fig.subplots_adjust(
        left=0.09,
        right=0.98,
        top=0.97,
        bottom=0.18,
        hspace=0.34,
        wspace=0.18,
    )

    save_figure(
        fig,
        outdir / "domain_evidence_response_profiles",
    )

    # ------------------------------------------------------------------
    # Figure 3: latency vs directionality.
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7.6, 5.5))

    merged = engineering.merge(
        model_summary[["model", "directionality"]],
        on="model",
    )

    for _, r in merged.iterrows():
        ax.scatter(
            r.mean_call_latency_seconds,
            r.directionality,
            s=75,
        )

        offset = SCATTER_LABEL_OFFSETS.get(
            r.model,
            (6, 6),
        )

        ax.annotate(
            MODEL_LABELS.get(r.model, r.model),
            (
                r.mean_call_latency_seconds,
                r.directionality,
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=ANNOTATION_SIZE,
        )

    ax.set_xlabel("Mean latency per call (s)")
    ax.set_ylabel("Directionality")
    ax.set_ylim(0, 1.05)

    style_axis(ax)

    ax.grid(alpha=0.25)

    fig.subplots_adjust(
        left=0.14,
        right=0.96,
        top=0.96,
        bottom=0.15,
    )

    save_figure(
        fig,
        outdir / "latency_directionality_tradeoff",
    )

    #-------------------------------------------------------------------
    # Figure 4: reproducibility vs evidential stability.
    # This is Figure 3 in the manuscript.
    # ------------------------------------------------------------------

    cons_model = (
        consistency.groupby("model")
        .agg(
            decision_agreement=(
                "decision_agreement",
                "mean",
            ),
            attribution_agreement=(
                "attribution_agreement",
                "mean",
            ),
        )
        .reset_index()
    )

    merged = cons_model.merge(
        model_summary[["model", "stability"]],
        on="model",
    )

    fig, ax = plt.subplots(figsize=(7.6, 5.5))

    # Plot each evaluator as a separate labelled series.
    # Labels are shown in the legend rather than next to the points.
    for m in order:
        r = merged[merged.model == m]

        if r.empty:
            continue

        r = r.iloc[0]

        ax.scatter(
            r.decision_agreement,
            r.stability,
            s=75,
            label=MODEL_LABELS.get(m, m),
        )

    ax.set_xlabel(
        "Decision agreement across repetitions"
    )

    ax.set_ylabel(
        "Evidential stability"
    )

    # Preserve the original analytical scale.
    ax.set_xlim(0.65, 1.01)
    ax.set_ylim(0.65, 1.01)

    style_axis(ax)

    ax.grid(alpha=0.25)

    # Common legend above the plotting area.
    ax.legend(
        ncol=3,
        frameon=False,
        fontsize=LEGEND_SIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.4,
        handletextpad=0.5,
    )

    # Reserve space for the external legend.
    fig.subplots_adjust(
        left=0.15,
        right=0.97,
        top=0.82,
        bottom=0.15,
    )

    save_figure(
        fig,
        outdir / "reproducibility_stability",
    )

    # ------------------------------------------------------------------
    # Figure 5: failure mode counts.
    # ------------------------------------------------------------------

    modes = [
        "F1 Evidential instability",
        "F2 Spurious adverse revision",
        "F3 Revision blindness",
        "F4a Counter-directional revision",
        "F4b Revision execution inconsistency",
    ]

    pivot = (
        failure_model_counts.pivot(
            index="model",
            columns="failure_mode",
            values="count",
        )
        .fillna(0)
    )

    pivot = pivot.reindex(order).fillna(0)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))

    x = np.arange(len(order))
    width = 0.15

    for i, mode in enumerate(modes):
        vals = [
            float(pivot.loc[m, mode])
            if mode in pivot.columns
            else 0
            for m in order
        ]

        ax.bar(
            x + (i - 2) * width,
            vals,
            width,
            label=mode.split(" ", 1)[0],
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [MODEL_LABELS[m] for m in order],
        fontsize=TICK_LABEL_SIZE,
    )

    ax.set_ylabel("Failure observations")

    style_axis(ax)

    # Legend outside the data region.
    ax.legend(
        ncol=5,
        frameon=False,
        fontsize=LEGEND_SIZE,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.4,
        handletextpad=0.5,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.subplots_adjust(
        top=0.86,
        bottom=0.15,
        left=0.10,
        right=0.98,
    )

    save_figure(
        fig,
        outdir / "failure_modes",
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--input-root",
        type=Path,
        default=Path("outputs/experiment"),
    )

    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis"),
    )

    ap.add_argument(
        "--expected-repetitions",
        type=int,
        default=3,
    )

    args = ap.parse_args()

    paths = discover_units(args.input_root)

    if not paths:
        raise SystemExit(
            f"No experimental units found under "
            f"{args.input_root}"
        )

    units = []
    conditions = []
    errors = []

    for p in paths:
        try:
            u, c = flatten_unit(p)
            units.append(u)
            conditions.extend(c)

        except Exception as e:
            errors.append(
                {
                    "file": str(p),
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
            )

    u = pd.DataFrame(units)
    c = pd.DataFrame(conditions)

    co = build_consistency(c)

    ms = summarize_behavior(
        c,
        ["model"],
    )

    ds = summarize_behavior(
        c,
        ["model", "domain"],
    )

    es = build_engineering(
        u,
        c,
        co,
    )

    fd, fc, fm = build_failure_tables(c)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, df in [
        ("unit_metrics", u),
        ("condition_metrics", c),
        ("consistency_metrics", co),
        ("model_summary", ms),
        ("model_domain_summary", ds),
        ("engineering_summary", es),
        ("failure_mode_details", fd),
        ("failure_modes_by_domain", fc),
        ("failure_modes_by_model", fm),
    ]:
        df.to_csv(
            args.output_dir / f"{name}.csv",
            index=False,
        )

    coverage = {}

    for m in MODELS:
        g = u[u.model == m]

        coverage[m] = {
            "units_found": len(g),
            "valid_units": (
                int(g.all_valid.sum())
                if len(g)
                else 0
            ),
            "cases_found": (
                int(g.case_id.nunique())
                if len(g)
                else 0
            ),
            "complete": bool(
                len(g)
                == 24 * args.expected_repetitions
                and int(g.all_valid.sum())
                == 24 * args.expected_repetitions
                and g.case_id.nunique() == 24
            ),
        }

    manifest = {
        "analysis_version": "0.2.0",
        "perspective": "Software Engineering",
        "files_discovered": len(paths),
        "files_loaded": len(u),
        "load_errors": errors,
        "coverage": coverage,
        "definitions": {
            "stability": (
                "T0 maintain + unchanged attribution"
            ),
            "specificity": (
                "TN avoids adverse revision"
            ),
            "sensitivity": (
                "TM weaken/withdraw rate"
            ),
            "directionality": (
                "TM adverse decision + "
                "non-positive attribution movement"
            ),
            "confidence_delta": (
                "revised minus initial confidence"
            ),
            "consistency": (
                "modal agreement across repetitions"
            ),
            "F1": (
                "Evidential instability under T0"
            ),
            "F2": (
                "Spurious adverse revision under TN"
            ),
            "F3": (
                "Revision blindness under TM"
            ),
            "F4a": (
                "Counter-directional strengthen under TM"
            ),
            "F4b": (
                "Declared weaken/withdraw but resulting "
                "attribution increases under TM"
            ),
        },
        "note": (
            "No aggregate evaluator score is computed. "
            "All evidence-response properties remain separate."
        ),
    }

    (
        args.output_dir / "analysis_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    figures(
        ms,
        ds,
        es,
        co,
        fm,
        args.output_dir / "figures",
    )

    print("=== ANALYSIS QA ===")

    print(
        f"Files discovered: {len(paths)} | "
        f"loaded: {len(u)} | "
        f"errors: {len(errors)}"
    )

    for m in MODELS:
        print(
            f"{m}: {coverage[m]}"
        )

    print(
        f"Failure observations: {len(fd)}"
    )

    print(
        f"Outputs: {args.output_dir}"
    )

    print(
        "Figures contain English labels and no internal "
        "titles; captions belong in LaTeX."
    )


if __name__ == "__main__":
    main()
