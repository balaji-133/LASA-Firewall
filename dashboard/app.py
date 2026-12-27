"""LASA-Firewall results dashboard.

    python -m streamlit run dashboard/app.py

Tabs: overview, reviewer report, tables, figures, controller logs, live inspection.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lasa.config import PROJECT_ROOT, load_base, load_snapshot, resolve_path  # noqa: E402

st.set_page_config(page_title="LASA-Firewall", layout="wide")


@st.cache_data
def find_runs():
    """Runs in <work_dir> (your own runs) and in experiments/ (the runs published with the code)."""
    roots = [resolve_path(load_base()["paths"]["work_dir"]), PROJECT_ROOT / "experiments"]
    return sorted({str(p.parent) for r in roots for p in r.glob("*/config_snapshot.yaml")})


runs = find_runs()
st.sidebar.title("LASA-Firewall")
if not runs:
    st.error("No runs found in experiments/ or in paths.work_dir. Run `python run.py --profile smoke` first.")
    st.stop()
run = Path(st.sidebar.selectbox("Run", runs, index=len(runs) - 1))
cfg = load_snapshot(str(run / "config_snapshot.yaml"), str(run))
res = run / "results"
st.sidebar.caption(f"profile: **{cfg['profile']}**")

tabs = st.tabs(["Overview", "Reviewer report", "Tables", "Figures", "Controller logs", "Live inspection"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    st.header("Three-tier latency-aware inspection")
    st.markdown("""
```
 inspection unit ──► TIER 0  GBDT + benign envelope + Mahalanobis anomaly ──ALLOW──► benign
                        │ suspicious
                        ▼
                     TIER 1  distilled 4-layer transformer (+ novelty score)
                        │ confidence < τ  or  novelty > e
                        ▼
                     TIER 2  BERT-base teacher re-inspection (fused probability) ──► decision
        ▲                                                               │
        └────── ADAPTIVE CONTROLLER: EWMA(P95 latency) vs budget → adjusts τ, e ◄──┘
```""")
    t4 = res / "tables" / "Table_04.csv"
    if t4.exists():
        st.subheader("Table 4 - detection performance")
        st.dataframe(pd.read_csv(t4), use_container_width=True, hide_index=True)
    t5 = res / "tables" / "Table_05.csv"
    if t5.exists():
        st.subheader("Table 5 - latency")
        st.dataframe(pd.read_csv(t5), use_container_width=True, hide_index=True)
    envf = run / "environment.json"
    if envf.exists():
        with st.expander("Environment"):
            st.json(pd.read_json(envf, typ="series").to_dict())

# ------------------------------------------------------------------ report
with tabs[1]:
    rp = res / "reviewer_report.html"
    if rp.exists():
        st.download_button("Download reviewer_report.html", rp.read_bytes(), file_name="reviewer_report.html")
        components.html(rp.read_text(encoding="utf-8"), height=1400, scrolling=True)
    else:
        st.info("Run the report stage: `python run.py --profile <name> --stage report`")

# ------------------------------------------------------------------ tables
with tabs[2]:
    files = sorted(glob.glob(str(res / "tables" / "*.csv")))
    if files:
        pick = st.selectbox("Table", [Path(f).stem for f in files])
        df = pd.read_csv(res / "tables" / f"{pick}.csv")
        st.dataframe(df, use_container_width=True, hide_index=True)
        x = res / "tables" / f"{pick}.xlsx"
        if x.exists():
            st.download_button(f"Download {pick}.xlsx", x.read_bytes(), file_name=f"{pick}.xlsx")

# ------------------------------------------------------------------ figures
with tabs[3]:
    figs = sorted(glob.glob(str(res / "figures" / "*.png")))
    cols = st.columns(2)
    for i, f in enumerate(figs):
        with cols[i % 2]:
            st.image(f, caption=Path(f).stem, use_container_width=True)

# ------------------------------------------------------------------ controller logs
with tabs[4]:
    logs = sorted(glob.glob(str(run / "benchmark" / "*_controller_log.csv")))
    if logs:
        pick = st.selectbox("Benchmark run", [Path(f).name.replace("_controller_log.csv", "") for f in logs])
        log = pd.read_csv(run / "benchmark" / f"{pick}_controller_log.csv")
        c1, c2 = st.columns(2)
        c1.line_chart(log.set_index("t_s")[["observed_p95_ms", "ewma_ms", "budget_ms"]])
        c2.line_chart(log.set_index("t_s")[["tau", "e"]])
        st.dataframe(log, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ live inspection
with tabs[5]:
    st.subheader("Inspect a real test sample through the trained pipeline (seed-0 models)")
    if not (run / "models").exists():
        st.info("No checkpoints in this run.")
    else:
        import torch
        from lasa.pipeline.online import OnlineInspector
        from lasa.stages.prepare import load_processed

        @st.cache_resource
        def get(run_s, ds):
            c = load_snapshot(str(Path(run_s) / "config_snapshot.yaml"), run_s)
            return OnlineInspector(c, ds, "lasa", torch.device("cpu")), load_processed(c, ds)

        c1, c2, c3 = st.columns(3)
        ds = c1.selectbox("Dataset", cfg["datasets"]["enabled"])
        part = c2.selectbox("Partition", ["test", "holdout"])
        insp, data = get(str(run), ds)
        n = len(data[f"y_{part}"])
        idx = c3.number_input(f"Sample index (0-{n - 1})", 0, n - 1, 0)
        tau = st.slider("τ (confidence threshold)", 0.5, 0.99, float(cfg["controller"]["tau_init"]), 0.01)
        e = st.slider("e (novelty-escalation threshold)", 0.0, 1.0, float(cfg["controller"]["e_init"]), 0.01)
        if st.button("Inspect"):
            x = data[f"X_{part}"][idx:idx + 1]
            out = insp.inspect(x, tau, e)
            truth = int(data[f"y_{part}"][idx])
            st.metric("Decision", "MALICIOUS" if out["pred"][0] else "BENIGN",
                      f"truth: {'malicious' if truth else 'benign'} ({data[f'fam_{part}'][idx]})")
            st.write({"resolved at tier": int(out["tier"][0]), "final score": float(out["score"][0]),
                      "tier-0 ms": round(out["t0_ms"], 3), "tier-1 ms": round(out["t1_ms"], 3),
                      "tier-2 ms": round(out["t2_ms"], 3), "sample id": str(data[f"ids_{part}"][idx])})
