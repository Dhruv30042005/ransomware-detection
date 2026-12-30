"""
Streamlit Security Operations Center (SOC) Dashboard
AI-Assisted Pre-Encryption Ransomware Detection Using Bi-LSTM & Random Forest
Final-Year B.Tech Capstone Project
"""

import os
from datetime import datetime, timezone
import time
from typing import Any, Dict, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="AI Pre-Encryption Ransomware Defense (Bi-LSTM)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 18px;
        color: #f8fafc;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        min-height: 112px;
    }
    .metric-title { font-size: 0.78rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 1.65rem; font-weight: 700; margin-top: 4px; color: #38bdf8; }
    .badge-low { background-color: #10b981; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.8rem; }
    .badge-medium { background-color: #f59e0b; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.8rem; }
    .badge-high { background-color: #f97316; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.8rem; }
    .badge-critical { background-color: #ef4444; color: white; padding: 3px 10px; border-radius: 9999px; font-weight: 700; font-size: 0.8rem; }
    .src-badge-live { background-color: rgba(16,185,129,0.2); border: 1px solid #10b981; color: #6ee7b7; padding: 2px 9px; border-radius: 6px; font-size: 0.72rem; font-weight: 700; }
    .src-badge-replay { background-color: rgba(168,85,247,0.2); border: 1px solid #a855f7; color: #d8b4fe; padding: 2px 9px; border-radius: 6px; font-size: 0.72rem; font-weight: 700; }
    .src-badge-eval { background-color: rgba(56,189,248,0.2); border: 1px solid #38bdf8; color: #7dd3fc; padding: 2px 9px; border-radius: 6px; font-size: 0.72rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


def fetch_api(endpoint: str, method: str = "GET", payload: Optional[dict] = None) -> Optional[Any]:
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "GET":
            resp = requests.get(url, timeout=4.0)
        elif method == "POST":
            resp = requests.post(url, json=payload, timeout=10.0)
        else:
            return None
        if resp.status_code in (200, 201):
            return resp.json()
        return None
    except requests.exceptions.RequestException:
        return None


# --- Fetch Live State ---
status_data = fetch_api("/api/status") or {}
models_status = fetch_api("/api/models/status") or {}
risk_data = fetch_api("/api/risk") or {}
events_data = fetch_api("/api/events?limit=50") or []
detections_data = fetch_api("/api/detections?limit=15") or []
stats_data = fetch_api("/api/statistics") or {"total_events": 0, "suspicious_events": 0, "by_type": {}, "by_extension": {}}
process_data = fetch_api("/api/processes") or []

is_monitoring = bool(status_data.get("is_monitoring", False))
lstm_info = models_status.get("lstm", {})
lstm_avail = bool(lstm_info.get("available", False))
active_model = models_status.get("active_model", status_data.get("active_model", "ensemble"))
window_fill = int(risk_data.get("window_fill", status_data.get("window_fill", 0)))
seq_len = int(risk_data.get("sequence_length", status_data.get("sequence_length", 20)))

# --- Sidebar ---
with st.sidebar:
    st.title("🛡️ Defense Controls")
    st.caption("Bi-LSTM + Random Forest Pre-Encryption Defense")

    st.markdown("---")
    st.subheader("Detection Model")
    if lstm_avail:
        st.success(f"● Bi-LSTM READY (TF {lstm_info.get('tf_version', '')})")
    else:
        st.warning("○ Bi-LSTM UNAVAILABLE (RF fallback)")

    mode_options = ["ensemble", "lstm", "random_forest"] if lstm_avail else ["random_forest"]
    mode_labels = {
        "ensemble": "Ensemble (70% Bi-LSTM + 30% RF)",
        "lstm": "Bi-LSTM Only (Temporal 20-step)",
        "random_forest": "Random Forest Baseline",
    }
    cur_idx = mode_options.index(active_model) if active_model in mode_options else 0
    selected_mode = st.selectbox(
        "Active Classifier",
        options=mode_options,
        index=cur_idx,
        format_func=lambda k: mode_labels.get(k, k),
    )
    if selected_mode != active_model and st.button("Apply Model Selection", use_container_width=True):
        res = fetch_api("/api/models/select", method="POST", payload={"model": selected_mode})
        if res:
            st.toast(f"Switched to {selected_mode}", icon="🧠")
            st.rerun()

    st.caption(f"LSTM Rolling Window Warm-Up: **{min(window_fill, seq_len)}/{seq_len}**")
    st.progress(min(1.0, window_fill / max(1, seq_len)))

    st.markdown("---")
    st.subheader("Monitoring Service")
    if is_monitoring:
        st.success("● File System Observer ACTIVE")
        if st.button("⏹ Stop Monitoring", use_container_width=True):
            fetch_api("/api/monitor/stop", method="POST")
            st.rerun()
    else:
        st.warning("○ File System Observer IDLE")
        if st.button("▶ Start Monitoring", use_container_width=True, type="primary"):
            fetch_api("/api/monitor/start", method="POST")
            st.rerun()

    current_dir = status_data.get("monitored_directory", "data/test_environment")
    new_dir = st.text_input("Target Directory", value=current_dir)
    if st.button("Update Directory", use_container_width=True):
        fetch_api("/api/monitor/directory", method="POST", payload={"directory_path": new_dir})
        st.rerun()

    st.markdown("---")
    st.subheader("Safe Demo Generators")
    st.caption("Non-destructive actions strictly inside `data/test_environment/`:")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🌱 Normal", use_container_width=True):
            with st.spinner("Generating benign activity..."):
                fetch_api("/api/demo/simulate-normal", method="POST")
                time.sleep(0.8)
                st.rerun()
    with c2:
        if st.button("🚨 Burst", use_container_width=True):
            with st.spinner("Simulating burst..."):
                fetch_api("/api/demo/simulate-suspicious", method="POST")
                time.sleep(1.2)
                st.rerun()

    if st.button("🧹 Reset Test Environment", use_container_width=True):
        fetch_api("/api/demo/reset-env", method="POST")
        st.toast("Test environment reset", icon="🧹")
        st.rerun()
    if st.button("🗑️ Clear Demo Events & Windows", use_container_width=True):
        fetch_api("/api/events/clear", method="POST")
        st.toast("Cleared events, detections & LSTM windows", icon="🗑️")
        st.rerun()

    st.markdown("---")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()
    auto_refresh = st.toggle("Live Auto-Refresh (3s)", value=False)
    if auto_refresh:
        time.sleep(3)
        st.rerun()


# --- Header ---
st.title("🛡️ AI-Assisted Pre-Encryption Ransomware Detection")
st.markdown(
    "**Defensive Cyber Operations Center** &nbsp;|&nbsp; "
    "macOS 10-Feature Behavioral Telemetry &nbsp;|&nbsp; "
    "**Bi-LSTM + Random Forest** &nbsp;|&nbsp; "
    "<span class='src-badge-live'>LIVE OBSERVATION</span> &nbsp;"
    "<span class='src-badge-replay'>SYNTHETIC REPLAY</span> &nbsp;"
    "<span class='src-badge-eval'>OFFLINE EVALUATION</span>",
    unsafe_allow_html=True,
)

if not status_data:
    st.error("⚠️ Backend API unreachable at `http://127.0.0.1:8000`. Run `python run.py all` or start FastAPI.")
    st.stop()

tab_live, tab_eval, tab_replay = st.tabs([
    "🟢 Live SOC Monitor",
    "📊 Model Evaluation & Comparison",
    "🧪 Synthetic Replay Lab",
])

# =====================================================================
# TAB 1: LIVE SOC MONITOR
# =====================================================================
with tab_live:
    st.markdown("<span class='src-badge-live'>LIVE OBSERVATION — Watchdog + psutil</span>", unsafe_allow_html=True)
    st.write("")

    threat_level = risk_data.get("threat_level", "LOW")
    risk_score = float(risk_data.get("risk_score", 0.0))
    prediction = risk_data.get("prediction", "NORMAL")
    confidence = float(risk_data.get("confidence", 1.0))
    used_model = risk_data.get("model_name", active_model)
    fallback_used = bool(risk_data.get("fallback_used", False))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">Threat Level</div>
            <div class="metric-value"><span class="badge-{threat_level.lower()}">{threat_level}</span></div>
            <small style="color:#94a3b8;">Source: live_monitor</small>
        </div>""", unsafe_allow_html=True)
    with k2:
        col_r = "#ef4444" if risk_score > 60 else ("#f59e0b" if risk_score > 30 else "#10b981")
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">Risk Score</div>
            <div class="metric-value" style="color:{col_r};">{risk_score:.1f}<span style="font-size:0.9rem;color:#64748b;">/100</span></div>
            <small style="color:#94a3b8;">{prediction}</small>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">Active Model</div>
            <div class="metric-value" style="font-size:1.1rem;color:#a855f7;">{used_model}</div>
            <small style="color:#94a3b8;">{'Warmup fallback' if fallback_used else f'Conf: {confidence*100:.1f}%'}</small>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">LSTM Window</div>
            <div class="metric-value" style="color:#38bdf8;">{min(window_fill, seq_len)}/{seq_len}</div>
            <small style="color:#94a3b8;">{'READY' if window_fill >= seq_len else 'WARMING UP'}</small>
        </div>""", unsafe_allow_html=True)
    with k5:
        susp_ev = int(stats_data.get("suspicious_events", 0))
        sc = "#ef4444" if susp_ev > 0 else "#10b981"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">Suspicious Ops</div>
            <div class="metric-value" style="color:{sc};">{susp_ev}</div>
            <small style="color:#94a3b8;">Total: {stats_data.get('total_events', 0):,}</small>
        </div>""", unsafe_allow_html=True)
    with k6:
        mc = "#10b981" if is_monitoring else "#94a3b8"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-title">Observer</div>
            <div class="metric-value" style="color:{mc};">{'ACTIVE' if is_monitoring else 'IDLE'}</div>
            <small style="color:#94a3b8;">Scope: {risk_data.get('attribution_scope', 'monitored_dir')}</small>
        </div>""", unsafe_allow_html=True)

    st.write("")
    if threat_level in ("HIGH", "CRITICAL") or prediction == "POTENTIAL_RANSOMWARE":
        st.error(
            f"🚨 **PRE-ENCRYPTION RANSOMWARE SIGNATURE DETECTED** — "
            f"Level: `{threat_level}` | Risk: `{risk_score:.1f}/100` | Model: `{used_model}`\n\n"
            f"Indicators: {', '.join(risk_data.get('triggering_indicators', ['Abnormal burst signature']))}"
        )

    r1c1, r1c2 = st.columns([1, 1])
    with r1c1:
        st.subheader("🎯 Real-Time Threat Gauge")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            title={"text": f"Risk Score ({threat_level})", "font": {"size": 17}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8", "thickness": 0.3},
                "bgcolor": "#1e293b",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16,185,129,0.45)"},
                    {"range": [30, 60], "color": "rgba(245,158,11,0.45)"},
                    {"range": [60, 80], "color": "rgba(249,115,22,0.55)"},
                    {"range": [80, 100], "color": "rgba(239,68,68,0.65)"},
                ],
                "threshold": {"line": {"color": "#ef4444", "width": 4}, "value": 80},
            },
        ))
        fig_gauge.update_layout(height=255, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)

    with r1c2:
        st.subheader("📊 File Event Distribution")
        by_type = stats_data.get("by_type", {})
        if by_type:
            df_type = pd.DataFrame(list(by_type.items()), columns=["Event Type", "Count"])
            fig_donut = px.pie(
                df_type, values="Count", names="Event Type", hole=0.5,
                color="Event Type",
                color_discrete_map={"modified": "#38bdf8", "created": "#10b981", "deleted": "#ef4444", "moved": "#f59e0b"},
            )
            fig_donut.update_layout(height=255, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No file operations recorded yet. Trigger a safe demo in the sidebar.")

    st.subheader("📈 Real-Time Behavioral Risk & Dual-Model Probability Trend")
    history_data = risk_data.get("history", [])
    if history_data:
        df_hist = pd.DataFrame(history_data)
    else:
        df_hist = pd.DataFrame([{
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "risk_score": risk_score, "lstm_probability": None, "rf_probability": None,
        }])

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=df_hist["timestamp"], y=df_hist["risk_score"],
        mode="lines+markers", name="Risk Score (0-100)",
        line=dict(color="#38bdf8", width=3), fill="tozeroy", fillcolor="rgba(56,189,248,0.12)",
    ))
    if "lstm_probability" in df_hist and df_hist["lstm_probability"].notna().any():
        fig_trend.add_trace(go.Scatter(
            x=df_hist["timestamp"], y=df_hist["lstm_probability"].astype(float) * 100.0,
            mode="lines", name="Bi-LSTM P(RW) × 100",
            line=dict(color="#a855f7", width=2, dash="solid"),
        ))
    if "rf_probability" in df_hist and df_hist["rf_probability"].notna().any():
        fig_trend.add_trace(go.Scatter(
            x=df_hist["timestamp"], y=df_hist["rf_probability"].astype(float) * 100.0,
            mode="lines", name="RF P(RW) × 100",
            line=dict(color="#f59e0b", width=2, dash="dash"),
        ))
    fig_trend.add_hrect(y0=0, y1=30, fillcolor="rgba(16,185,129,0.08)", line_width=0)
    fig_trend.add_hrect(y0=80, y1=100, fillcolor="rgba(239,68,68,0.10)", line_width=0)
    fig_trend.update_layout(
        height=270, margin=dict(l=20, r=20, t=15, b=20),
        yaxis=dict(range=[0, 105], title="Score / Probability (%)", gridcolor="#334155"),
        xaxis=dict(title="Evaluation Timestamp", gridcolor="#334155"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")
    st.subheader("🧠 10 Shared macOS-Native Behavioral Features")
    features = risk_data.get("features", {})
    if features:
        keys = list(features.keys())
        fc1 = st.columns(5)
        for i, k in enumerate(keys[:5]):
            fc1[i].metric(k.replace("_", " ").title(), features[k])
        fc2 = st.columns(5)
        for i, k in enumerate(keys[5:10]):
            fc2[i].metric(k.replace("_", " ").title(), features[k])

    indicators = risk_data.get("triggering_indicators", [])
    if indicators:
        st.markdown("**Active Behavioral Indicators:**")
        for ind in indicators:
            st.markdown(f"- ⚠️ {ind}")

    st.markdown("---")
    st.subheader("🚨 Detection Alert History")
    if detections_data:
        df_det = pd.DataFrame(detections_data)
        cols = ["id", "timestamp", "severity", "risk_score", "prediction", "model_name", "data_source", "window_ready", "affected_files_count", "mitigation_action"]
        st.dataframe(df_det[[c for c in cols if c in df_det.columns]], use_container_width=True, hide_index=True)
    else:
        st.success("No ransomware alerts logged yet.")

    st.markdown("---")
    st.subheader("⚙️ Active Monitored Processes & Simulated Quarantine")
    st.caption("Simulated containment updates database state ONLY — no OS processes are ever terminated.")
    if process_data:
        pc1, pc2 = st.columns([3, 1])
        with pc1:
            df_proc = pd.DataFrame(process_data)
            st.dataframe(
                df_proc[["pid", "process_name", "cpu_percent", "memory_percent", "open_files_count", "is_quarantined"]],
                use_container_width=True, hide_index=True,
            )
        with pc2:
            sel_pid = st.number_input("Target PID", value=int(process_data[0]["pid"]), step=1)
            q1, q2 = st.columns(2)
            if q1.button("🛡️ Quarantine", use_container_width=True):
                fetch_api(f"/api/processes/{sel_pid}/quarantine", method="POST", payload={"quarantine": True})
                st.toast(f"Simulated quarantine applied to PID {sel_pid}", icon="🛡️")
                st.rerun()
            if q2.button("🔓 Release", use_container_width=True):
                fetch_api(f"/api/processes/{sel_pid}/quarantine", method="POST", payload={"quarantine": False})
                st.toast(f"Released PID {sel_pid}", icon="🔓")
                st.rerun()

    st.markdown("---")
    st.subheader("📝 Live File-System Events Feed")
    if events_data:
        df_ev = pd.DataFrame(events_data)
        ev_cols = ["id", "timestamp", "event_type", "file_path", "process_name", "pid", "is_suspicious", "details"]
        st.dataframe(df_ev[[c for c in ev_cols if c in df_ev.columns]].head(25), use_container_width=True, hide_index=True)
    else:
        st.info("No recent file events recorded.")


# =====================================================================
# TAB 2: MODEL EVALUATION & COMPARISON (OFFLINE)
# =====================================================================
with tab_eval:
    st.markdown("<span class='src-badge-eval'>OFFLINE EVALUATION — Held-Out Synthetic Test Processes</span>", unsafe_allow_html=True)
    st.write("")
    st.warning(
        "⚠️ **Academic Disclaimer:** All offline evaluation metrics below are computed on **synthetic temporal behavioral data** "
        "with process-level train/val/test splitting. They must **NOT** be represented as real-world ransomware detection performance."
    )

    metrics_resp = fetch_api("/api/models/metrics") or {}
    comp = metrics_resp.get("comparison")

    if comp:
        rf_w = comp["random_forest"]["window_metrics"]
        ls_w = comp["lstm"]["window_metrics"]
        rf_r = comp["random_forest"]["pre_encryption_replay"]
        ls_r = comp["lstm"]["pre_encryption_replay"]

        st.subheader("Apples-to-Apples Comparison: Bi-LSTM vs Random Forest")
        st.caption(f"Dataset: {comp.get('dataset')} | Test Processes: {comp.get('test_processes')} | Test Windows: {comp.get('test_windows')}")

        m_cols = st.columns(6)
        m_cols[0].metric("LSTM Accuracy", f"{ls_w['accuracy']*100:.2f}%", f"{(ls_w['accuracy']-rf_w['accuracy'])*100:+.2f}% vs RF")
        m_cols[1].metric("LSTM F1-Score", f"{ls_w['f1_score']*100:.2f}%", f"{(ls_w['f1_score']-rf_w['f1_score'])*100:+.2f}% vs RF")
        m_cols[2].metric("LSTM ROC-AUC", f"{ls_w['roc_auc']:.4f}", f"{ls_w['roc_auc']-rf_w['roc_auc']:+.4f} vs RF")
        m_cols[3].metric("LSTM PR-AUC", f"{ls_w['pr_auc']:.4f}", f"{ls_w['pr_auc']-rf_w['pr_auc']:+.4f} vs RF")
        m_cols[4].metric("Pre-Enc Det. Rate", f"{ls_r['pre_encryption_detection_rate']*100:.1f}%", f"RF: {rf_r['pre_encryption_detection_rate']*100:.1f}%")
        m_cols[5].metric("Mean Lead Time", f"{ls_r['mean_detection_lead_time_steps']} steps", f"Early FP: {ls_r['early_pre_behavior_false_alarm_rate']*100:.1f}%")

        comp_df = pd.DataFrame([
            {
                "Metric": label,
                "Random Forest (1×10)": rf_val,
                "Bi-LSTM (20×10)": ls_val,
            }
            for label, rf_val, ls_val in [
                ("Accuracy", rf_w["accuracy"], ls_w["accuracy"]),
                ("Precision", rf_w["precision"], ls_w["precision"]),
                ("Recall", rf_w["recall"], ls_w["recall"]),
                ("F1-Score", rf_w["f1_score"], ls_w["f1_score"]),
                ("ROC-AUC", rf_w["roc_auc"], ls_w["roc_auc"]),
                ("PR-AUC (Avg Precision)", rf_w["pr_auc"], ls_w["pr_auc"]),
                ("Window FPR", rf_w["fpr"], ls_w["fpr"]),
                ("Window FNR", rf_w["fnr"], ls_w["fnr"]),
                ("Pre-Encryption Detection Rate", rf_r["pre_encryption_detection_rate"], ls_r["pre_encryption_detection_rate"]),
                ("Early Pre-Behavior FP Rate", rf_r["early_pre_behavior_false_alarm_rate"], ls_r["early_pre_behavior_false_alarm_rate"]),
                ("Mean Latency (steps after onset)", rf_r["mean_detection_latency_steps"], ls_r["mean_detection_latency_steps"]),
                ("Mean Lead Time (steps before enc)", rf_r["mean_detection_lead_time_steps"], ls_r["mean_detection_lead_time_steps"]),
                ("Inference (ms / window)", rf_r["inference_ms_per_window"], ls_r["inference_ms_per_window"]),
            ]
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.subheader("False Positive Rate by Benign Workload Subtype")
        wl_rows = []
        for wl in sorted(ls_r.get("benign_fp_rate_by_workload", {}).keys()):
            wl_rows.append({
                "Benign Workload": wl,
                "RF Ever-Alerted Rate": rf_r["benign_fp_rate_by_workload"].get(wl, 0.0),
                "Bi-LSTM Ever-Alerted Rate": ls_r["benign_fp_rate_by_workload"].get(wl, 0.0),
            })
        if wl_rows:
            st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)

        st.subheader("Generated Evaluation Graphs")
        avail_plots = metrics_resp.get("available_plots", [])
        g1, g2 = st.columns(2)
        if "confusion_matrix" in avail_plots:
            g1.image(f"{API_BASE_URL}/api/models/plots/confusion_matrix", caption="Confusion Matrix (Bi-LSTM, 10-Feature Held-Out Test)")
        if "roc_curve" in avail_plots:
            g2.image(f"{API_BASE_URL}/api/models/plots/roc_curve", caption="ROC Curve (Bi-LSTM vs Random Forest)")
        g3, g4 = st.columns(2)
        if "precision_recall_curve" in avail_plots:
            g3.image(f"{API_BASE_URL}/api/models/plots/precision_recall_curve", caption="Precision-Recall Curve (Bi-LSTM vs Random Forest)")
        if "lead_time" in avail_plots:
            g4.image(f"{API_BASE_URL}/api/models/plots/lead_time", caption="Simulated Pre-Encryption Detection Lead Time")
        g5, g6 = st.columns(2)
        if "rf_vs_lstm_comparison" in avail_plots:
            g5.image(f"{API_BASE_URL}/api/models/plots/rf_vs_lstm_comparison", caption="Metric Comparison: RF vs Bi-LSTM")
        if "training_curves" in avail_plots:
            g6.image(f"{API_BASE_URL}/api/models/plots/training_curves", caption="Bi-LSTM Training Curves")
    else:
        st.info("Offline LSTM evaluation artifacts not found. Run `python run.py train-lstm` to generate them.")


# =====================================================================
# TAB 3: SYNTHETIC REPLAY LAB
# =====================================================================
with tab_replay:
    st.markdown("<span class='src-badge-replay'>SYNTHETIC REPLAY — Read-Only Held-Out Sequences (No Real Files Touched)</span>", unsafe_allow_html=True)
    st.write("")
    st.markdown(
        "Replay held-out benign workloads (including difficult `backup_archive`, `compiler_build`, `cloud_sync`) "
        "and simulated ransomware profiles (`rapid_burst`, `staged_recon`, `stealthy_slow`) step-by-step through "
        "the Bi-LSTM and Random Forest models."
    )

    prof_resp = fetch_api("/api/models/replay-profiles") or {}
    profiles = prof_resp.get("profiles", [])
    if profiles:
        prof_map = {p["profile"]: p for p in profiles}
        chosen = st.selectbox(
            "Select Held-Out Synthetic Profile",
            options=list(prof_map.keys()),
            format_func=lambda k: f"{k} ({prof_map[k]['category']}, PID {prof_map[k]['process_id']})",
        )
        if st.button("▶ Run Causal Step-by-Step Replay", type="primary"):
            with st.spinner(f"Replaying profile '{chosen}'..."):
                rep = fetch_api("/api/models/predict-replay", method="POST", payload={"profile": chosen})
            if rep:
                tl = pd.DataFrame(rep["timeline"])
                beh = rep["behavior_onset"]
                enc = rep["encryption_onset"]
                c_a, c_b, c_c, c_d = st.columns(4)
                c_a.metric("Data Source", rep["data_source"])
                c_b.metric("Behavior Onset", "N/A (Benign)" if beh < 0 else f"t = {beh}")
                c_c.metric("First LSTM Alert", "None" if rep["first_alert_t"] is None else f"t = {rep['first_alert_t']}")
                c_d.metric("Lead Time vs Encryption", "N/A" if rep["lead_time_steps"] is None else f"{rep['lead_time_steps']} steps")

                fig_rep = go.Figure()
                if tl["lstm_probability"].notna().any():
                    fig_rep.add_trace(go.Scatter(
                        x=tl["t"], y=tl["lstm_probability"], mode="lines+markers",
                        name="Bi-LSTM P(suspicious)", line=dict(color="#38bdf8", width=3),
                    ))
                fig_rep.add_trace(go.Scatter(
                    x=tl["t"], y=tl["rf_probability"], mode="lines",
                    name="RF Baseline P(suspicious)", line=dict(color="#f59e0b", width=2, dash="dash"),
                ))
                fig_rep.add_hline(y=0.5, line_dash="dot", line_color="#94a3b8", annotation_text="Alert threshold (0.5)")
                if beh >= 0:
                    fig_rep.add_vline(x=beh, line_dash="dash", line_color="#facc15", annotation_text=f"Behavior Onset ({beh})")
                if enc >= 0:
                    fig_rep.add_vline(x=enc, line_dash="dash", line_color="#ef4444", annotation_text=f"Encryption Onset ({enc})")
                fig_rep.update_layout(
                    height=380, yaxis=dict(range=[-0.05, 1.05], title="P(Suspicious / Ransomware)"),
                    xaxis=dict(title="Timestep (t)"),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)",
                )
                st.plotly_chart(fig_rep, use_container_width=True)
                st.dataframe(tl, use_container_width=True, hide_index=True)
    else:
        st.info("No replay profiles available yet. Run `python run.py train-lstm`.")
