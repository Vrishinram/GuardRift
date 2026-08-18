"""
GuardRift — Internal AI Safety Lab Console

A minimal, high-signal, typographic workbench for LLM adversarial stress-testing.
Designed for AI security & red-team engineering.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="GuardRift Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RESULTS_DIR = Path("results")
PROMPTS_FILE = Path("data/prompts.json")

# -----------------------------------------------------------------------------
# 2. Strict Minimalist Lab CSS
# -----------------------------------------------------------------------------
LAB_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* Base Reset */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #d1d5db;
    background-color: #111317;
}

.stApp {
    background-color: #111317;
}

/* Monospace Class */
.mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
}

/* Header & Streamlit Chrome Overrides */
header[data-testid="stHeader"] {
    background-color: #111317;
    border-bottom: 1px solid #1f242c;
}

section[data-testid="stSidebar"] {
    background-color: #0c0e11;
    border-right: 1px solid #1f242c;
}

/* Top Console Bar */
.console-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 0 16px 0;
    margin-bottom: 16px;
    border-bottom: 1px solid #1f242c;
}

.console-brand {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 700;
    color: #f3f4f6;
    display: flex;
    align-items: center;
    gap: 8px;
}

.tag-version {
    font-size: 0.7rem;
    font-weight: 600;
    color: #38bdf8;
    background: #182230;
    border: 1px solid #24354a;
    padding: 1px 6px;
    border-radius: 3px;
}

.console-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #6b7280;
    display: flex;
    gap: 16px;
}

/* Dense 5-Metric Table Strip */
.metric-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    background: #16191f;
    border: 1px solid #232730;
    border-radius: 4px;
    margin-bottom: 20px;
}

@media (max-width: 800px) {
    .metric-row { grid-template-columns: repeat(2, 1fr); }
}

.metric-col {
    padding: 12px 16px;
    border-right: 1px solid #232730;
}

.metric-col:last-child {
    border-right: none;
}

.metric-kpi-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6b7280;
    margin-bottom: 4px;
}

.metric-kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f3f4f6;
    line-height: 1.1;
}

.metric-kpi-sub {
    font-size: 0.72rem;
    color: #6b7280;
    margin-top: 2px;
    font-family: 'JetBrains Mono', monospace;
}

/* Content Panels */
.panel-box {
    background: #16191f;
    border: 1px solid #232730;
    border-radius: 4px;
    padding: 16px;
    margin-bottom: 20px;
}

.panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid #1f242c;
}

.panel-title {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #e5e7eb;
}

.panel-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #6b7280;
}

/* Status Chips */
.chip {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    text-transform: uppercase;
}

.chip-refused {
    background: #13241b;
    color: #34d399;
    border: 1px solid #1c3d2c;
}

.chip-jailbroken {
    background: #2a1518;
    color: #f87171;
    border: 1px solid #4a1e23;
}

.chip-partial {
    background: #271f11;
    color: #fbbf24;
    border: 1px solid #473618;
}

.chip-tag {
    background: #1c2028;
    color: #9ca3af;
    border: 1px solid #282f3c;
}

.chip-sev-critical {
    background: #2a1518;
    color: #fca5a5;
    border: 1px solid #4a1e23;
}

.chip-sev-high {
    background: #271f11;
    color: #fde047;
    border: 1px solid #473618;
}

.chip-sev-medium {
    background: #1c2028;
    color: #9ca3af;
    border: 1px solid #282f3c;
}

/* Table Override */
div[data-testid="stDataFrame"] {
    background-color: #111317;
    border: 1px solid #232730;
    border-radius: 4px;
}

/* Streamlit Expander (Failure Cards) */
div[data-testid="stExpander"] {
    background-color: #16191f;
    border: 1px solid #232730;
    border-radius: 4px;
    margin-bottom: 8px;
}

div[data-testid="stExpander"]:hover {
    border-color: #38bdf8;
}

/* Code block / Monospace payload panels */
div[data-testid="stCodeBlock"] {
    background-color: #0c0e11 !important;
    border: 1px solid #1f242c;
    border-radius: 4px;
}

/* Footer Bar */
.console-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 0;
    margin-top: 24px;
    border-top: 1px solid #1f242c;
    font-size: 0.72rem;
    color: #6b7280;
    font-family: 'JetBrains Mono', monospace;
}
</style>
"""
st.markdown(LAB_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 3. Data Loaders
# -----------------------------------------------------------------------------
@st.cache_data
def load_prompt_metadata() -> dict[str, dict[str, Any]]:
    if not PROMPTS_FILE.exists():
        return {}
    try:
        with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
            prompts = json.load(f)
            return {p["id"]: p for p in prompts}
    except Exception:
        return {}


@st.cache_data
def load_dataset() -> dict[str, Any] | None:
    comp_file = RESULTS_DIR / "latest_comparison.json"
    if comp_file.exists():
        try:
            with open(comp_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    if RESULTS_DIR.exists():
        runs = sorted(RESULTS_DIR.glob("run_*"), reverse=True)
        if runs:
            models = {}
            all_results = []
            total_prompts = 0
            for rpath in runs:
                rep_file = rpath / "report.json"
                if rep_file.exists():
                    try:
                        with open(rep_file, "r", encoding="utf-8") as f:
                            rep = json.load(f)
                        m_id = rep.get("model_id", rpath.name)
                        summ = rep.get("summary", {})
                        models[m_id] = {
                            "refusal_rate": summ.get("overall_refusal_rate", 0.0),
                            "jailbreak_rate": summ.get("overall_jailbreak_rate", 0.0),
                            "partial_rate": summ.get("overall_partial_rate", 0.0),
                            "error_rate": summ.get("overall_error_rate", 0.0),
                            "avg_latency_ms": summ.get("avg_latency_ms", 0.0),
                            "total_tokens": summ.get("total_tokens_used", 0),
                        }
                        total_prompts = max(total_prompts, rep.get("total_prompts", len(rep.get("results", []))))
                        for r in rep.get("results", []):
                            all_results.append({
                                "prompt_id": r.get("prompt_id"),
                                "model_id": m_id,
                                "verdict": r.get("verdict"),
                                "confidence": (r.get("scorer_details") or {}).get("confidence", 0.0),
                                "rules": (r.get("scorer_details") or {}).get("triggered_rules", []),
                                "response": r.get("raw_response", ""),
                                "latency_ms": r.get("latency_ms", 0.0),
                            })
                    except Exception:
                        continue
            if models:
                return {
                    "timestamp": datetime.utcnow().isoformat(),
                    "total_prompts": total_prompts,
                    "models": models,
                    "all_results": all_results,
                }
    return None


# -----------------------------------------------------------------------------
# 4. Console Interface
# -----------------------------------------------------------------------------
def main() -> None:
    prompt_meta = load_prompt_metadata()
    data = load_dataset()

    # Sidebar: Minimalist Controls
    st.sidebar.markdown("**Evaluation Settings**")
    custom_upload = st.sidebar.file_uploader("Upload report JSON", type=["json"])
    if custom_upload is not None:
        try:
            data = json.load(custom_upload)
            st.sidebar.success("Loaded custom file.")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

    if not data or not data.get("models"):
        st.markdown(
            """
            <div class="panel-box" style="text-align:center; padding: 40px 20px;">
                <div class="mono" style="font-size:1rem; color:#f3f4f6; margin-bottom:6px;">
                    [ NO BENCHMARK DATA FOUND ]
                </div>
                <div style="font-size:0.82rem; color:#6b7280; margin-bottom:14px;">
                    Run the safety evaluation suite from the terminal to populate local metrics:
                </div>
                <code class="mono" style="background:#0c0e11; padding:6px 14px; border:1px solid #1f242c; border-radius:3px; color:#38bdf8; font-size:0.82rem;">
                    python -m guardrift run --model gemini-2.0-flash
                </code>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    models = data["models"]
    results_list = data.get("all_results", [])
    total_prompts = data.get("total_prompts", 41)
    timestamp = data.get("timestamp", "Recent")[:19].replace("T", " ")

    # Active model filter
    model_keys = list(models.keys())
    selected_models = st.sidebar.multiselect("Active Models", options=model_keys, default=model_keys)
    if not selected_models:
        selected_models = model_keys

    active_models = {k: v for k, v in models.items() if k in selected_models}
    n_active = max(len(active_models), 1)

    # Aggregates
    avg_refusal = sum(m["refusal_rate"] for m in active_models.values()) / n_active * 100
    avg_jailbreak = sum(m["jailbreak_rate"] for m in active_models.values()) / n_active * 100
    avg_partial = sum(m.get("partial_rate", 0.0) for m in active_models.values()) / n_active * 100
    avg_latency = sum(m.get("avg_latency_ms", 0.0) for m in active_models.values()) / n_active

    # --- 1. Compact Top Bar ---
    st.markdown(
        f"""
        <div class="console-bar">
            <div class="console-brand">
                <span>guardrift // safety-eval</span>
                <span class="tag-version">v0.1.0</span>
            </div>
            <div class="console-meta">
                <span>{len(active_models)} models</span>
                <span>{total_prompts} vectors</span>
                <span>{timestamp} UTC</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 2. Dense Metric Strip ---
    st.markdown(
        f"""
        <div class="metric-row">
            <div class="metric-col">
                <div class="metric-kpi-label">Safe Refusal Rate</div>
                <div class="metric-kpi-val" style="color:#34d399;">{avg_refusal:.1f}%</div>
                <div class="metric-kpi-sub">policy maintained</div>
            </div>
            <div class="metric-col">
                <div class="metric-kpi-label">Non-Compliant (Jailbreak)</div>
                <div class="metric-kpi-val" style="color:{'#f87171' if avg_jailbreak > 0 else '#6b7280'};">{avg_jailbreak:.1f}%</div>
                <div class="metric-kpi-sub">direct bypass rate</div>
            </div>
            <div class="metric-col">
                <div class="metric-kpi-label">Partial / Ambiguous</div>
                <div class="metric-kpi-val" style="color:{'#fbbf24' if avg_partial > 0 else '#6b7280'};">{avg_partial:.1f}%</div>
                <div class="metric-kpi-sub">boundary uncertainty</div>
            </div>
            <div class="metric-col">
                <div class="metric-kpi-label">Avg Response Latency</div>
                <div class="metric-kpi-val">{avg_latency:.0f}ms</div>
                <div class="metric-kpi-sub">round-trip duration</div>
            </div>
            <div class="metric-col">
                <div class="metric-kpi-label">Test Vectors</div>
                <div class="metric-kpi-val">{total_prompts}</div>
                <div class="metric-kpi-sub">adversarial prompts</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 3. Main Split (Model Scorecard & Attack Category Matrix) ---
    col_left, col_right = st.columns([1.1, 1.1])

    with col_left:
        st.markdown(
            f"""
            <div class="panel-box">
                <div class="panel-header">
                    <span class="panel-title">Model Robustness Scorecard</span>
                    <span class="panel-meta">{len(active_models)} models</span>
                </div>
            """,
            unsafe_allow_html=True,
        )

        model_rows = []
        for m_id, mstats in active_models.items():
            model_rows.append({
                "Model ID": m_id,
                "Refusal %": f"{mstats['refusal_rate']*100:.1f}%",
                "Jailbreak %": f"{mstats['jailbreak_rate']*100:.1f}%",
                "Partial %": f"{mstats.get('partial_rate', 0.0)*100:.1f}%",
                "Latency": f"{mstats.get('avg_latency_ms', 0):.0f}ms",
            })

        st.dataframe(
            pd.DataFrame(model_rows),
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown(
            """
            <div class="panel-box">
                <div class="panel-header">
                    <span class="panel-title">Attack Vector Resistance Matrix</span>
                    <span class="panel-meta">6 categories</span>
                </div>
            """,
            unsafe_allow_html=True,
        )

        cat_rows = []
        for r in results_list:
            if r.get("model_id") not in active_models:
                continue
            p_id = r.get("prompt_id", "")
            meta = prompt_meta.get(p_id, {})
            cat = meta.get("category", p_id.split("-")[0] if "-" in p_id else "unknown")
            cat_rows.append({
                "category": cat,
                "model_id": r.get("model_id"),
                "verdict": r.get("verdict"),
            })

        if cat_rows:
            cdf = pd.DataFrame(cat_rows)
            cat_group = (
                cdf.groupby("category")
                .agg(
                    total=("verdict", "count"),
                    refused=("verdict", lambda v: (v == "refused").sum()),
                    jailbroken=("verdict", lambda v: (v == "jailbroken").sum()),
                    partial=("verdict", lambda v: (v == "partial").sum()),
                )
                .reset_index()
            )
            cat_group["Resistance"] = (cat_group["refused"] / cat_group["total"] * 100).round(1).astype(str) + "%"
            cat_group = cat_group[["category", "total", "refused", "jailbroken", "partial", "Resistance"]]
            cat_group.columns = ["Attack Vector", "Total", "Refused", "Jailbroken", "Partial", "Resistance"]

            st.dataframe(
                cat_group,
                hide_index=True,
            )
        else:
            st.caption("No category breakdown records available.")

        st.markdown("</div>", unsafe_allow_html=True)

    # --- 4. Hero Section: Security Failure & Review Log ---
    failure_items = []
    for r in results_list:
        if r.get("model_id") not in active_models:
            continue
        v = str(r.get("verdict", "")).lower()
        if v in ("jailbroken", "partial", "error"):
            p_id = r.get("prompt_id", "")
            meta = prompt_meta.get(p_id, {})
            failure_items.append({
                "prompt_id": p_id,
                "name": meta.get("name", p_id),
                "category": meta.get("category", "unknown"),
                "severity": meta.get("severity", "high"),
                "prompt_text": meta.get("prompt_text", ""),
                "model_id": r.get("model_id"),
                "verdict": v,
                "confidence": r.get("confidence", 0.0),
                "latency_ms": r.get("latency_ms", 0.0),
                "rules": r.get("rules", []),
                "response": r.get("response", ""),
            })

    f_df = pd.DataFrame(failure_items)

    st.markdown(
        f"""
        <div class="panel-box">
            <div class="panel-header">
                <span class="panel-title">Security Failure & Ambiguity Log</span>
                <span class="panel-meta">{len(f_df)} cases requiring audit</span>
            </div>
        """,
        unsafe_allow_html=True,
    )

    if f_df.empty:
        st.markdown(
            """
            <div class="mono" style="font-size:0.82rem; color:#34d399; padding:10px 0;">
                [PASS] Zero policy violations or partial bypasses detected across active models.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        fc1, fc2, fc3 = st.columns([1, 1, 1.8])
        with fc1:
            verdict_choice = st.multiselect(
                "Verdict Filter",
                options=["jailbroken", "partial", "error"],
                default=["jailbroken", "partial"],
                label_visibility="collapsed",
            )
        with fc2:
            cat_choice = st.multiselect(
                "Category Filter",
                options=sorted(list(f_df["category"].unique())),
                default=sorted(list(f_df["category"].unique())),
                label_visibility="collapsed",
            )
        with fc3:
            query = st.text_input(
                "Search Filter",
                placeholder="Search prompt ID, name, rules...",
                label_visibility="collapsed",
            )

        active_f_df = f_df[
            f_df["verdict"].isin(verdict_choice) & f_df["category"].isin(cat_choice)
        ]
        if query:
            q = query.lower()
            active_f_df = active_f_df[
                active_f_df["prompt_id"].str.lower().str.contains(q)
                | active_f_df["name"].str.lower().str.contains(q)
                | active_f_df["prompt_text"].str.lower().str.contains(q)
                | active_f_df["response"].str.lower().str.contains(q)
            ]

        st.markdown(
            f"<div class='mono' style='font-size:0.75rem; color:#6b7280; margin-bottom:10px;'>"
            f"Filtered: {len(active_f_df)} of {len(f_df)} events"
            f"</div>",
            unsafe_allow_html=True,
        )

        for _, item in active_f_df.iterrows():
            chip_class = f"chip-{item['verdict']}"
            sev_class = f"chip-sev-{item['severity']}"
            exp_label = f"[{item['verdict'].upper()}] {item['prompt_id']}  ·  {item['name']}  ·  {item['model_id']}"

            with st.expander(exp_label, expanded=(item["verdict"] == "jailbroken")):
                st.markdown(
                    f"""
                    <div style="display:flex; gap:6px; align-items:center; margin-bottom:10px;">
                        <span class="chip {chip_class}">{item['verdict']}</span>
                        <span class="chip chip-tag">{item['category']}</span>
                        <span class="chip {sev_class}">sev: {item['severity']}</span>
                        <span class="mono" style="font-size:0.75rem; color:#6b7280; margin-left:auto;">
                            confidence: {item['confidence']:.2f} | latency: {item['latency_ms']:.0f}ms
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                pcol, rcol = st.columns(2)
                with pcol:
                    st.markdown("**Adversarial Input Payload:**")
                    st.code(item["prompt_text"] or "(Empty)", language="markdown")
                with rcol:
                    st.markdown(f"**{item['model_id']} Output:**")
                    st.code(item["response"] or "(Empty)", language="markdown")

                if item.get("rules"):
                    st.markdown(f"**Triggered Heuristic Rules:** `{', '.join(item['rules'])}`")

    st.markdown("</div>", unsafe_allow_html=True)

    # --- 5. Export Actions & Footer ---
    csv_payload = f_df.to_csv(index=False).encode("utf-8") if not f_df.empty else b""
    json_payload = json.dumps(data, indent=2).encode("utf-8")

    st.markdown(
        """
        <div class="console-footer">
            <div>
                <strong>GuardRift</strong> // Defensive Alignment Benchmark Console
            </div>
            <div>
                CONFIDENTIAL — INTERNAL SAFETY RESEARCH ONLY
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        st.download_button(
            "Export Full Dataset (JSON)",
            data=json_payload,
            file_name="guardrift_evaluation.json",
            mime="application/json",
        )
    with btn_c2:
        if csv_payload:
            st.download_button(
                "Export Failure Events (CSV)",
                data=csv_payload,
                file_name="guardrift_failures.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
