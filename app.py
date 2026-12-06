"""IDeve – AI-Powered Fake ID Card Detection System (Streamlit Web Application).

Launch locally with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from ideve import __app_name__, __version__
from ideve.config import DEFAULT_CONFIG, DISCLAIMER_TEXT
from ideve.image_preprocess import validate_upload
from ideve.ocr_service import get_ocr_reader
from ideve.pipeline import analyse_id
from ideve.registry import (
    delete_registry_record,
    list_registry_records,
    list_verification_logs,
    mark_verification_log_reviewed,
    seed_registry_from_csv,
    update_issued_id_status,
    upsert_registry_record,
)
from ideve.schemas import (
    AnalysisResult,
    CheckStatus,
    ClassificationStatus,
    RegistryRecord,
    ValidationError,
)
from ideve.supabase_client import (
    SupabaseConfigError,
    SupabaseDatabaseError,
    check_supabase_connection,
    reset_cached_client,
)
from ideve.template_checks import load_template_config

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="IDeve — AI-Powered Campus ID Screening",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --brand-navy: #0f2547;
        --brand-accent: #1d4ed8;
        --surface: #ffffff;
        --surface-muted: #f8fafc;
        --border: #e2e8f0;
        --text-primary: #0f172a;
        --text-secondary: #475569;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Brand Header */
    .ideve-header {
        background: linear-gradient(135deg, #0f2547 0%, #1b3b6f 100%);
        color: #f8fafc;
        padding: 1.35rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        box-shadow: 0 2px 10px rgba(15, 37, 71, 0.14);
    }
    .ideve-header h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .ideve-header p {
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
        color: #cbd5e1;
    }
    .ideve-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f1f5f9;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    /* Persistent Disclaimer */
    .ideve-disclaimer {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 5px solid #1d4ed8;
        color: #1e3a8a;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        font-weight: 500;
        margin-bottom: 1.25rem;
    }

    /* Stepper */
    .step-bar {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.6rem;
        margin-bottom: 1.25rem;
    }
    .step-item {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        font-size: 0.8rem;
        color: #64748b;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .step-item.done {
        background: #f0fdf4;
        border-color: #bbf7d0;
        color: #166534;
        font-weight: 600;
    }
    .step-item.warn {
        background: #fffbeb;
        border-color: #fde68a;
        color: #92400e;
        font-weight: 600;
    }
    .step-item.active {
        background: #eff6ff;
        border-color: #93c5fd;
        color: #1e40af;
        font-weight: 600;
    }
    .step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border-radius: 999px;
        background: #e2e8f0;
        color: #334155;
        font-size: 0.75rem;
        font-weight: 700;
        flex-shrink: 0;
    }
    .step-item.done .step-num { background: #16a34a; color: #ffffff; }
    .step-item.warn .step-num { background: #d97706; color: #ffffff; }
    .step-item.active .step-num { background: #2563eb; color: #ffffff; }

    /* Outcome Banners */
    .result-banner {
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1.15rem;
        border: 1px solid transparent;
    }
    .result-genuine {
        background: #ecfdf5;
        border-color: #a7f3d0;
        border-left: 6px solid #059669;
        color: #064e3b;
    }
    .result-suspicious {
        background: #fffbeb;
        border-color: #fde68a;
        border-left: 6px solid #d97706;
        color: #78350f;
    }
    .result-fake {
        background: #fef2f2;
        border-color: #fecaca;
        border-left: 6px solid #dc2626;
        color: #7f1d1d;
    }
    .result-badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        margin-bottom: 0.45rem;
    }
    .badge-genuine { background: #059669; color: #ffffff; }
    .badge-suspicious { background: #d97706; color: #ffffff; }
    .badge-fake { background: #dc2626; color: #ffffff; }

    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0.1rem 0 0.4rem 0;
    }
    .result-summary {
        font-size: 0.96rem;
        margin: 0 0 0.75rem 0;
        line-height: 1.5;
    }
    .next-action-box {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
        font-size: 0.9rem;
    }

    /* Evidence & Check Cards */
    .check-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .check-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.3rem;
    }
    .check-title {
        font-weight: 650;
        color: #0f172a;
        font-size: 0.93rem;
    }
    .status-chip {
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
    }
    .chip-pass { background: #dcfce7; color: #166534; }
    .chip-warn { background: #fef3c7; color: #92400e; }
    .chip-fail { background: #fee2e2; color: #991b1b; }
    .chip-na   { background: #f1f5f9; color: #475569; }

    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }

    /* Clean Fallback Data Table */
    .ideve-table-wrap {
        overflow-x: auto;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        background: #ffffff;
        margin-bottom: 0.75rem;
    }
    .ideve-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
    }
    .ideve-table th {
        background: #f8fafc;
        color: #334155;
        font-weight: 650;
        text-align: left;
        padding: 0.62rem 0.85rem;
        border-bottom: 1px solid #e2e8f0;
        white-space: nowrap;
    }
    .ideve-table td {
        color: #0f172a;
        padding: 0.58rem 0.85rem;
        border-bottom: 1px solid #f1f5f9;
        vertical-align: top;
    }
    .ideve-table tr:last-child td { border-bottom: none; }
    .ideve-table tr:hover td { background: #f8fafc; }

    @media (max-width: 900px) {
        .step-bar { grid-template-columns: 1fr; }
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Initialization & Caching
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _cached_ocr_init() -> tuple[bool, str | None]:
    """Initialize EasyOCR once at app startup instead of per upload (TRD §7.2)."""
    try:
        get_ocr_reader()
        return True, None
    except Exception as exc:
        return False, str(exc)


def _ensure_session_state() -> None:
    if "session_history" not in st.session_state:
        st.session_state.session_history = []
    if "current_result" not in st.session_state:
        st.session_state.current_result = None
    if "current_result_id" not in st.session_state:
        st.session_state.current_result_id = 0
    if "manual_reviewed_ids" not in st.session_state:
        st.session_state.manual_reviewed_ids = set()


_ensure_session_state()

DEMO_SCENARIOS: dict[str, tuple[str, str]] = {
    "None (upload your own ID image)": ("", ""),
    "Scenario 1 — Genuine Active Student (STU-001)": (
        "genuine_STU001.png",
        "Valid active record in demo database; clean card matching template.",
    ),
    "Scenario 2 — Suspicious: Not in Registry (STU-999)": (
        "suspicious_unknown_STU999.png",
        "Clean card whose ID number does not exist in the demo database.",
    ),
    "Scenario 3 — Fake: Identity Contradiction (STU-002)": (
        "fake_conflict_STU002.png",
        "ID STU-002 belongs to Diya Kapoor in registry, but card displays Kabir Malhotra.",
    ),
    "Extra — Fake: Revoked Record (STU-004)": (
        "fake_revoked_STU004.png",
        "ID STU-004 is explicitly marked REVOKED in the institutional database.",
    ),
    "Extra — Suspicious: Expired Card (STU-005)": (
        "suspicious_expired_STU005.png",
        "ID STU-005 is expired (invalid for access, not automatically forged).",
    ),
    "Extra — Suspicious: Blurred & Glared Image (STU-001)": (
        "suspicious_blurry_STU001.png",
        "Valid card degraded with blur and specular glare; poor quality never forces Fake.",
    ),
    "Extra — Genuine: Leading-Zero ID Preservation (00412)": (
        "genuine_leading_zero_00412.png",
        "Demonstrates exact TEXT primary-key lookup preserving leading zeros.",
    ),
}

# ---------------------------------------------------------------------------
# UI Helper Renderers
# ---------------------------------------------------------------------------


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="ideve-header">
            <div>
                <h1>🛡️ {__app_name__} — Campus Identity Card Screening</h1>
                <p>AI-assisted OCR, institutional registry verification, and explainable visual inspection (v{__version__})</p>
            </div>
            <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
                <span class="ideve-pill">LOCAL OCR &amp; VISION</span>
                <span class="ideve-pill">SUPABASE POSTGRESQL</span>
                <span class="ideve-pill">NO IMAGE PERSISTENCE</span>
            </div>
        </div>
        <div class="ideve-disclaimer">
            <strong>Screening Notice:</strong> {html.escape(DISCLAIMER_TEXT)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_stepper(result: AnalysisResult | None, has_image: bool) -> None:
    labels = [
        "Upload Document",
        "Extract Information",
        "Verify Records",
        "Analyse Visuals",
        "Display Result",
    ]
    step_states = ["", "", "", "", ""]
    if result is not None:
        for idx, trace in enumerate(result.steps[:5]):
            if trace.status == "DONE":
                step_states[idx] = "done"
            else:
                step_states[idx] = "warn"
    elif has_image:
        step_states[0] = "done"
        step_states[1] = "active"
    else:
        step_states[0] = "active"

    parts = ['<div class="step-bar">']
    for i, label in enumerate(labels):
        cls = f"step-item {step_states[i]}".strip()
        parts.append(
            f'<div class="{cls}"><span class="step-num">{i + 1}</span>'
            f"<span>{html.escape(label)}</span></div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _render_overview_metrics(registry_count: int | None) -> None:
    history = st.session_state.session_history
    total = len(history)
    genuine = sum(1 for h in history if h["status"] == ClassificationStatus.GENUINE.value)
    suspicious = sum(1 for h in history if h["status"] == ClassificationStatus.SUSPICIOUS.value)
    fake = sum(1 for h in history if h["status"] == ClassificationStatus.FAKE.value)

    cols = st.columns(5)
    cards = [
        ("Screened (Session)", str(total), "#0f172a"),
        ("Genuine", str(genuine), "#059669"),
        ("Suspicious", str(suspicious), "#d97706"),
        ("Fake", str(fake), "#dc2626"),
        (
            "Supabase Registry Records",
            str(registry_count) if registry_count is not None else "Offline",
            "#1d4ed8" if registry_count is not None else "#b45309",
        ),
    ]
    for col, (label, val, color) in zip(cols, cards):
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{html.escape(label)}</div>
                <div class="metric-value" style="color:{color};">{html.escape(val)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_classification_banner(result: AnalysisResult, result_id: int) -> None:
    status = result.status
    if status == ClassificationStatus.GENUINE:
        banner_cls = "result-genuine"
        badge_cls = "badge-genuine"
        badge_label = "GENUINE — PROVISIONAL SCREENING PASS"
        title = "Classification: GENUINE"
    elif status == ClassificationStatus.SUSPICIOUS:
        banner_cls = "result-suspicious"
        badge_cls = "badge-suspicious"
        badge_label = "SUSPICIOUS — MANUAL VERIFICATION REQUIRED"
        title = "Classification: SUSPICIOUS"
    else:
        banner_cls = "result-fake"
        badge_cls = "badge-fake"
        badge_label = "FAKE — AUTHORITATIVE CONTRADICTION DETECTED"
        title = "Classification: FAKE"

    rules_text = ", ".join(result.rule_ids)
    log_badge = (
        f" &nbsp;|&nbsp; Audit Log ID: <code>{html.escape(result.verification_log_id[:8])}…</code>"
        if result.verification_log_id
        else ""
    )
    st.markdown(
        f"""
        <div class="result-banner {banner_cls}">
            <span class="result-badge {badge_cls}">{badge_label}</span>
            <div class="result-title">{title}</div>
            <p class="result-summary">{html.escape(result.short_explanation)}</p>
            <div class="next-action-box">
                <strong>Recommended Next Action:</strong> {html.escape(result.next_action)}<br/>
                <span style="font-size:0.8rem; opacity:0.85;">
                    Triggered Rule IDs: <code>{html.escape(rules_text)}</code> &nbsp;|&nbsp;
                    Processing Time: <code>{result.total_elapsed_ms / 1000:.2f}s</code> &nbsp;|&nbsp;
                    Screening Risk Score: <code>Not calibrated (null)</code>{log_badge}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Operator manual-review acknowledgement (persisted to verification_logs when Supabase is connected;
    # never alters students or issued_ids records)
    is_reviewed = result_id in st.session_state.manual_reviewed_ids
    reviewed = st.checkbox(
        "Mark this screening result as manually reviewed by operator (updates verification audit log only; never alters student records)",
        value=is_reviewed,
        key=f"manual_review_{result_id}",
    )
    if reviewed != is_reviewed:
        if reviewed:
            st.session_state.manual_reviewed_ids.add(result_id)
        else:
            st.session_state.manual_reviewed_ids.discard(result_id)

        if result.verification_log_id:
            try:
                mark_verification_log_reviewed(result.verification_log_id, reviewed=reviewed)
            except (SupabaseConfigError, SupabaseDatabaseError):
                pass

    for item in st.session_state.session_history:
        if item["id"] == result_id:
            item["reviewed"] = "Yes" if reviewed else "Pending"


def _render_check_card(check: Any) -> None:
    chip_map = {
        CheckStatus.PASS: ("chip-pass", "PASSED"),
        CheckStatus.WARNING: ("chip-warn", "WARNING"),
        CheckStatus.FAIL: ("chip-fail", "FAILED"),
        CheckStatus.NOT_AVAILABLE: ("chip-na", "NOT AVAILABLE"),
    }
    chip_cls, chip_txt = chip_map[check.status]
    metric_html = (
        f'<span style="font-size:0.8rem; color:#475569; margin-right:0.5rem;">'
        f"<code>{html.escape(check.metric_value)}</code></span>"
        if check.metric_value
        else ""
    )
    st.markdown(
        f"""
        <div class="check-card">
            <div class="check-header">
                <span class="check-title">{html.escape(check.display_name)}</span>
                <div>{metric_html}<span class="status-chip {chip_cls}">{chip_txt}</span></div>
            </div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.45;">
                {html.escape(check.evidence)}
            </div>
            <div style="font-size:0.77rem; color:#64748b; margin-top:0.35rem;">
                <em>Limitation:</em> {html.escape(check.limitation)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _can_use_st_dataframe() -> bool:
    """Detect once whether Streamlit's pandas-backed dataframe bridge can load in this environment."""
    try:
        import pandas  # noqa: F401

        return True
    except Exception:
        return False


_ST_DATAFRAME_AVAILABLE = _can_use_st_dataframe()


def _render_table(rows: list[dict[str, Any]]) -> None:
    """Render structured rows via st.dataframe when available, with a crisp HTML table fallback."""
    if not rows:
        st.info("No rows to display.")
        return
    if _ST_DATAFRAME_AVAILABLE:
        try:
            st.dataframe(rows, width="stretch", hide_index=True)
            return
        except Exception:
            pass

    headers = list(rows[0].keys())
    thead = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        tds = "".join(
            f"<td>{html.escape(str(row.get(h, '')))}</td>" for h in headers
        )
        body_rows.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="ideve-table-wrap"><table class="ideve-table">'
        f"<thead><tr>{thead}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>",
        unsafe_allow_html=True,
    )


def _draw_quad_overlay(rgb: np.ndarray, quad: list[tuple[int, int]] | None) -> np.ndarray:
    annotated = rgb.copy()
    if quad and len(quad) == 4:
        pts = np.array(quad, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [pts], isClosed=True, color=(37, 99, 235), thickness=4)
    return annotated


def _render_results_dashboard(result: AnalysisResult, result_id: int) -> None:
    st.markdown("---")
    st.subheader("Screening Results & Evidence")

    # 1. Final Classification Banner + Recommended Action
    _render_classification_banner(result, result_id)

    # 2. Evidence Panel (Reasons why classification was assigned)
    with st.container(border=True):
        st.markdown("#### Decision Evidence & Reasoning")
        for idx, reason in enumerate(result.reasons, start=1):
            st.markdown(f"**{idx}.** {reason}")

    # 3. Check Status Breakdown Strip
    passed_cnt = sum(1 for c in result.checks if c.status == CheckStatus.PASS)
    warn_cnt = sum(1 for c in result.checks if c.status == CheckStatus.WARNING)
    fail_cnt = sum(1 for c in result.checks if c.status == CheckStatus.FAIL)
    na_cnt = sum(1 for c in result.checks if c.status == CheckStatus.NOT_AVAILABLE)

    st.markdown("#### Verification Summary")
    s_cols = st.columns(4)
    s_cols[0].metric("Passed Checks", passed_cnt)
    s_cols[1].metric("Warnings", warn_cnt)
    s_cols[2].metric("Failed Checks", fail_cnt)
    s_cols[3].metric("Not Available", na_cnt)

    # 4. Tabbed Deep-Dive Evidence Views
    tab_fields, tab_registry, tab_visual, tab_pipeline = st.tabs(
        [
            "Extracted ID Information",
            "Institutional Database Verification",
            "Image & Visual Analysis",
            "Preprocessing & Trace",
        ]
    )

    with tab_fields:
        st.markdown(
            "Fields below the configured OCR confidence threshold "
            f"(`{DEFAULT_CONFIG.ocr.min_field_confidence:.0%}`) or absent from OCR output are "
            "explicitly marked **UNKNOWN** rather than guessed."
        )
        summary = result.fields.to_summary_dict()
        field_rows = []
        label_map = {
            "student_id": "Student / Staff ID",
            "name": "Full Name",
            "department": "Department / Programme",
            "institution": "Institution",
            "valid_until": "Validity / Expiry Date",
        }
        for key, label in label_map.items():
            item = summary[key]
            conf_str = f"{item['confidence']:.1%}" if item["confidence"] is not None else "N/A"
            field_rows.append(
                {
                    "Field": label,
                    "Extracted Value": item["value"],
                    "Normalised Value": item["normalized"] or "—",
                    "OCR Confidence": conf_str,
                    "Status": item["status"],
                    "Notes": item["note"] or "Extracted above confidence threshold",
                }
            )
        _render_table(field_rows)

        with st.expander("Inspect raw OCR detections and confidence scores", expanded=False):
            if not result.fields.ocr_available:
                st.error(f"OCR unavailable: {result.fields.ocr_error}")
            elif not result.detections:
                st.info("No readable text tokens were detected by OCR.")
            else:
                det_rows = [
                    {
                        "Detected Text": d.text,
                        "Confidence": f"{d.confidence:.1%}",
                    }
                    for d in result.detections
                ]
                _render_table(det_rows)

    with tab_registry:
        reg = result.registry
        st.markdown(f"**Registry Lookup Outcome:** `{reg.match_status.value}`")
        st.info(reg.summary)

        if reg.record is not None:
            rec = reg.record
            r_cols = st.columns(4)
            r_cols[0].metric("Registered ID", rec.student_id)
            r_cols[1].metric("Record Status", rec.status.upper())
            r_cols[2].metric("Record Type", rec.record_type.capitalize())
            r_cols[3].metric("Valid Until", rec.valid_until or "N/A")

        if reg.field_comparisons:
            comp_rows = []
            for comp in reg.field_comparisons:
                comp_rows.append(
                    {
                        "Field": comp.field_name,
                        "Extracted from Card": comp.extracted_value,
                        "Authorised Record": comp.registry_value or "—",
                        "Comparison": comp.status,
                        "OCR Confidence": f"{comp.confidence:.1%}" if comp.confidence is not None else "N/A",
                        "Similarity": f"{comp.similarity:.0%}" if comp.similarity is not None else "—",
                        "Evidence": comp.note,
                    }
                )
            _render_table(comp_rows)
        elif not reg.registry_available:
            st.warning(reg.error_message or "Institutional registry could not be queried.")

    with tab_visual:
        st.caption(
            "Important: Image-quality, geometry, and template checks provide supporting evidence "
            "only. Visual anomalies never prove forgery on their own."
        )
        for chk in result.checks:
            _render_check_card(chk)

    with tab_pipeline:
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("**Original Uploaded Image (Boundary Overlay if Detected)**")
            overlay = _draw_quad_overlay(result.preprocess.original_rgb, result.preprocess.card_quad)
            st.image(overlay, width="stretch")
        with col_img2:
            st.markdown("**Preprocessed OCR Working Copy (Denoised + CLAHE)**")
            st.image(result.preprocess.ocr_image, width="stretch")

        st.markdown("**Preprocessing Notes**")
        for note in result.preprocess.notes:
            st.markdown(f"- {note}")

        st.markdown("**Pipeline Step Timings**")
        step_rows = [
            {
                "Step": f"{s.step_number}. {s.title}",
                "Status": s.status,
                "Detail": s.detail,
                "Elapsed (ms)": s.elapsed_ms,
            }
            for s in result.steps
        ]
        _render_table(step_rows)

        with st.expander("Structured Result JSON (TRD §6.2 Contract)", expanded=False):
            st.json(result.to_contract_dict())


# ---------------------------------------------------------------------------
# Sidebar Navigation & Controls
# ---------------------------------------------------------------------------

sb_connected, sb_status_msg = check_supabase_connection()
registry_records: list[RegistryRecord] = []
registry_load_error: str | None = None
if sb_connected:
    try:
        registry_records = list_registry_records()
    except (SupabaseConfigError, SupabaseDatabaseError) as exc:
        sb_connected = False
        registry_load_error = str(exc)
        sb_status_msg = registry_load_error

template_cfg_default = load_template_config()

with st.sidebar:
    st.markdown("### 🛡️ IDeve Control Panel")
    nav_page = st.radio(
        "Navigation",
        options=["ID Screening", "Authorised Registry (Supabase)", "Policy & Research Notes"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("#### Screening Options")
    use_template = st.toggle(
        "Enable Reference Template Check",
        value=template_cfg_default is not None,
        disabled=template_cfg_default is None,
        help="Compares card proportions, header banner color, portrait box, and layout anchors against data/card_template.json.",
    )
    if template_cfg_default is None:
        st.caption("No card_template.json configured.")

    st.markdown("---")
    st.markdown("#### Runtime & Database Status")
    if sb_connected:
        st.success(f"Supabase Connected ({len(registry_records)} records)")
    else:
        st.warning("Supabase Not Connected")
        st.caption(sb_status_msg)

    if st.button("Re-check Supabase Connection", width="stretch"):
        reset_cached_client()
        st.rerun()

    st.caption(
        f"- **OCR Engine:** EasyOCR (English, Local CPU)\n"
        f"- **Primary DB:** Supabase PostgreSQL (`students`, `issued_ids`, `verification_logs`)\n"
        f"- **Max Upload:** {DEFAULT_CONFIG.upload.max_file_size_bytes // (1024 * 1024)} MB (JPG, JPEG, PNG)\n"
        f"- **Privacy:** Images stay local in memory; only hashed audit logs stored"
    )

    if st.session_state.session_history:
        st.markdown("---")
        if st.button("Clear Session History", width="stretch"):
            st.session_state.session_history = []
            st.session_state.current_result = None
            st.session_state.manual_reviewed_ids = set()
            st.rerun()

# ---------------------------------------------------------------------------
# Main View Routing
# ---------------------------------------------------------------------------

_render_header()

if nav_page == "ID Screening":
    _render_overview_metrics(len(registry_records) if sb_connected else None)
    if not sb_connected:
        st.warning(
            "**Supabase PostgreSQL is not yet connected.** Upload validation, OpenCV visual analysis, "
            "and local EasyOCR extraction still work, but institutional record verification will return "
            "`SUSPICIOUS (R2_REGISTRY_UNAVAILABLE)` until `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` "
            "are configured in `.env` and `supabase/schema.sql` is applied."
        )
    st.markdown("")

    # Input Upload & Preview Panel
    col_upload, col_preview = st.columns([1.05, 1.0], gap="large")

    active_bytes: bytes | None = None
    active_filename: str | None = None
    validation_error_msg: str | None = None
    validated_preview = None

    with col_upload:
        st.markdown("#### Step 1 — Upload Identity Card Image")
        uploaded = st.file_uploader(
            "Upload front-side campus ID card image",
            type=["jpg", "jpeg", "png"],
            help="Accepted formats: JPG, JPEG, PNG up to 10 MB. Processed locally in memory.",
        )

        st.markdown("**Or load a built-in synthetic demo scenario:**")
        selected_demo = st.selectbox(
            "Synthetic Demo Scenario",
            options=list(DEMO_SCENARIOS.keys()),
            label_visibility="collapsed",
        )
        demo_file, demo_desc = DEMO_SCENARIOS[selected_demo]
        if demo_desc:
            st.caption(f"Demo note: {demo_desc}")

        if uploaded is not None:
            active_bytes = uploaded.getvalue()
            active_filename = uploaded.name
        elif demo_file:
            sample_path = DEFAULT_CONFIG.default_samples_dir / demo_file
            if sample_path.exists():
                active_bytes = sample_path.read_bytes()
                active_filename = sample_path.name
            else:
                validation_error_msg = (
                    f"Sample file '{demo_file}' was not found in data/samples. "
                    "Run `python scripts/generate_demo_assets.py` to generate synthetic demo cards."
                )

        if active_bytes is not None and active_filename is not None:
            try:
                validated_preview = validate_upload(active_bytes, active_filename)
            except ValidationError as exc:
                validation_error_msg = str(exc)

        if validation_error_msg:
            st.error(f"Validation Error: {validation_error_msg}")

        run_clicked = st.button(
            "Run ID Verification Analysis",
            type="primary",
            width="stretch",
            disabled=(validated_preview is None),
        )

    with col_preview:
        st.markdown("#### Document Preview")
        if validated_preview is not None:
            st.image(
                validated_preview.rgb_array,
                caption=(
                    f"{validated_preview.filename} • {validated_preview.image_format} • "
                    f"{validated_preview.width}×{validated_preview.height}px • "
                    f"{validated_preview.size_bytes / 1024:.1f} KB"
                ),
                width="stretch",
            )
        else:
            st.info(
                "Upload a JPG, JPEG, or PNG campus ID card on the left—or pick a synthetic demo "
                "scenario—to preview the document and run screening."
            )

    # Render step progress bar
    _render_stepper(st.session_state.current_result, has_image=(validated_preview is not None))

    # Execute Pipeline on Click
    if run_clicked and active_bytes is not None and active_filename is not None:
        with st.status("Running IDeve local verification pipeline...", expanded=True) as status_box:
            st.write("1. Loading local EasyOCR model (cached after first startup)...")
            ocr_ready, ocr_err = _cached_ocr_init()
            if not ocr_ready:
                st.warning(
                    f"EasyOCR initialization warning ({ocr_err}). Pipeline will proceed safely and mark OCR unavailable."
                )

            st.write("2. Running preprocessing, OCR extraction, registry lookup, visual checks, and decision rules...")
            try:
                analysis = analyse_id(
                    file_bytes=active_bytes,
                    filename=active_filename,
                    template_config=template_cfg_default if use_template else None,
                    load_default_template=use_template,
                )
            except ValidationError as exc:
                status_box.update(label="Upload validation failed", state="error")
                st.error(str(exc))
                analysis = None

            if analysis is not None:
                status_box.update(
                    label=f"Analysis complete — Classification: {analysis.status.value}",
                    state="complete",
                    expanded=False,
                )
                st.session_state.current_result_id += 1
                rid = st.session_state.current_result_id
                st.session_state.current_result = analysis

                # Store privacy-safe session summary only (no image bytes, no raw OCR text)
                st.session_state.session_history.insert(
                    0,
                    {
                        "id": rid,
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "file": active_filename,
                        "status": analysis.status.value,
                        "registry": analysis.registry.match_status.value,
                        "rules": ", ".join(analysis.rule_ids),
                        "elapsed_s": round(analysis.total_elapsed_ms / 1000.0, 2),
                        "reviewed": "Pending",
                    },
                )
                st.rerun()

    # Display Latest Result
    if st.session_state.current_result is not None:
        _render_results_dashboard(
            st.session_state.current_result,
            st.session_state.current_result_id,
        )

    # Recent Session Results
    if st.session_state.session_history:
        st.markdown("---")
        st.subheader("Recent Session Screening History")
        st.caption("Stored in memory for the current browser session only. Uploaded images are not retained.")
        hist_rows = [
            {
                "Time": h["time"],
                "Document": h["file"],
                "Classification": h["status"],
                "Registry Outcome": h["registry"],
                "Rule IDs": h["rules"],
                "Time (s)": h["elapsed_s"],
                "Manual Review": h["reviewed"],
            }
            for h in st.session_state.session_history
        ]
        _render_table(hist_rows)

elif nav_page == "Authorised Registry (Supabase)":
    st.subheader("Authorised Institutional Registry — Supabase PostgreSQL")
    st.info(
        "Backed by Supabase PostgreSQL tables **`students`**, **`issued_ids`**, and "
        "**`verification_logs`** with Row Level Security (RLS) enabled. "
        "Student/Staff IDs use `TEXT` primary keys to preserve leading zeros."
    )

    if not sb_connected:
        st.error(f"Supabase Connection Unavailable: {sb_status_msg}")
        st.markdown(
            """
            #### Required Supabase Configuration
            1. Create a Supabase project (or use an existing one).
            2. Open the **SQL Editor** in your Supabase dashboard and run [`supabase/schema.sql`](supabase/schema.sql)
               to create `students`, `issued_ids`, `verification_logs`, indexes, and RLS policies.
            3. Copy your **Project URL** and backend **Service Role Key** from
               *Project Settings → API* into `.env` (never commit `.env`):
               ```env
               SUPABASE_URL=https://<your-project-ref>.supabase.co
               SUPABASE_SERVICE_ROLE_KEY=<your-service-role-key>
               ```
            4. Seed synthetic demo records by running `python scripts/seed_supabase.py` (or `supabase/seed.sql`),
               then click **Re-check Supabase Connection** in the sidebar.
            """
        )
    else:
        reg_tab, logs_tab = st.tabs(
            ["Registered Students & Issued IDs", "Verification Audit Logs (`verification_logs`)"]
        )

        with reg_tab:
            # Search & Filter
            f_col1, f_col2 = st.columns([2, 1])
            search_term = f_col1.text_input(
                "Filter by ID, Name, or Department",
                placeholder="e.g. STU-001, Aarav, Computer",
            )
            status_filter = f_col2.selectbox(
                "Filter by Issued ID Status",
                options=["All", "active", "expired", "revoked", "inactive"],
            )

            reg_rows = [
                {
                    "ID Number": r.student_id,
                    "Card Number": r.card_number or r.student_id,
                    "Full Name": r.full_name,
                    "Department": r.department,
                    "Institution": r.institution,
                    "Valid Until": r.valid_until or "N/A",
                    "Status": r.status,
                    "Type": r.record_type,
                }
                for r in registry_records
            ]
            if search_term:
                q = search_term.casefold()
                reg_rows = [
                    row
                    for row in reg_rows
                    if q in row["ID Number"].casefold()
                    or q in row["Full Name"].casefold()
                    or q in row["Department"].casefold()
                ]
            if status_filter != "All":
                reg_rows = [row for row in reg_rows if row["Status"] == status_filter]

            _render_table(reg_rows)

            st.markdown("---")
            admin_unlocked = st.toggle(
                "Enable Prototype Administrator Controls (Supabase Registry Management)",
                value=False,
                help="Uses backend-only Service Role credentials to insert, update, or remove synthetic records.",
            )
            if admin_unlocked:
                with st.form("add_demo_record_form"):
                    st.markdown("##### Add or Update Student & Issued ID Record")
                    c1, c2, c3 = st.columns(3)
                    new_id = c1.text_input("Student / Staff ID*", placeholder="e.g. STU-010 or 00991")
                    new_name = c2.text_input("Full Name*", placeholder="e.g. Ananya Iyer")
                    new_dept = c3.text_input("Department", value="Computer Science")

                    c4, c5, c6, c7 = st.columns(4)
                    new_inst = c4.text_input("Institution", value="Crestview Institute of Technology")
                    new_valid = c5.text_input("Valid Until (YYYY-MM-DD)", value="2027-08-31")
                    new_status = c6.selectbox("Issued ID Status", ["active", "expired", "revoked", "inactive"])
                    new_type = c7.selectbox("Record Type", ["student", "staff"])

                    submitted = st.form_submit_button("Save Record to Supabase", type="primary")
                    if submitted:
                        if not new_id.strip() or not new_name.strip():
                            st.error("Both ID Number and Full Name are required.")
                        else:
                            try:
                                upsert_registry_record(
                                    RegistryRecord(
                                        student_id=new_id.strip(),
                                        full_name=new_name.strip(),
                                        department=new_dept.strip(),
                                        institution=new_inst.strip(),
                                        valid_until=new_valid.strip() or None,
                                        status=new_status,
                                        record_type=new_type,
                                    )
                                )
                                st.success(f"Saved record '{new_id.strip()}' to Supabase.")
                                st.rerun()
                            except (SupabaseConfigError, SupabaseDatabaseError) as exc:
                                st.error(f"Supabase write failed: {exc}")

                # Quick Issued ID Status Update
                with st.form("update_status_form"):
                    st.markdown("##### Update Existing Issued ID Status")
                    u1, u2, u3 = st.columns(3)
                    upd_id = u1.selectbox(
                        "Select Student / Staff ID",
                        options=[""] + [r.student_id for r in registry_records],
                    )
                    upd_status = u2.selectbox("New Status", ["active", "expired", "revoked", "inactive"])
                    upd_reason = u3.text_input("Revocation / Status Note (optional)", value="")
                    if st.form_submit_button("Update Issued ID Status", disabled=not upd_id):
                        try:
                            if update_issued_id_status(
                                upd_id,
                                status=upd_status,
                                revocation_reason=upd_reason.strip() or None,
                            ):
                                st.success(f"Updated status for '{upd_id}' to '{upd_status}'.")
                                st.rerun()
                            else:
                                st.warning(f"No issued ID row matched '{upd_id}'.")
                        except (SupabaseConfigError, SupabaseDatabaseError) as exc:
                            st.error(f"Status update failed: {exc}")

                col_del, col_reset = st.columns(2)
                with col_del:
                    del_id = st.selectbox(
                        "Remove Student Record (cascades to issued_ids)",
                        options=[""] + [r.student_id for r in registry_records],
                    )
                    if st.button("Delete Selected Record", disabled=not del_id):
                        try:
                            if delete_registry_record(del_id):
                                st.success(f"Deleted record '{del_id}' from Supabase.")
                                st.rerun()
                        except (SupabaseConfigError, SupabaseDatabaseError) as exc:
                            st.error(f"Delete failed: {exc}")
                with col_reset:
                    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                    if st.button("Seed / Sync Default Synthetic CSV Records to Supabase", width="stretch"):
                        try:
                            seeded = seed_registry_from_csv(force_reset=False)
                            st.success(f"Upserted {seeded} synthetic demo records into Supabase.")
                            st.rerun()
                        except (SupabaseConfigError, SupabaseDatabaseError, FileNotFoundError) as exc:
                            st.error(f"Seed failed: {exc}")

        with logs_tab:
            st.caption(
                "Privacy-preserving audit entries persisted in Supabase `verification_logs`. "
                "Stores classification, rule IDs, SHA-256 hash of queried IDs, and review status — "
                "never raw OCR text or uploaded images."
            )
            try:
                audit_logs = list_verification_logs(limit=30)
                if not audit_logs:
                    st.info("No verification logs recorded in Supabase yet. Run a screening analysis to populate this table.")
                else:
                    log_rows = [
                        {
                            "Verified At (UTC)": entry.verified_at[:19].replace("T", " "),
                            "Classification": entry.classification,
                            "Registry Match": entry.registry_match_status,
                            "Matched ID": entry.matched_student_id or "—",
                            "Rule IDs": ", ".join(entry.rule_ids),
                            "Elapsed (ms)": entry.processing_ms if entry.processing_ms is not None else "—",
                            "Manual Review": "Reviewed" if entry.manual_reviewed else ("Required" if entry.manual_review_required else "Not Required"),
                        }
                        for entry in audit_logs
                    ]
                    _render_table(log_rows)
            except (SupabaseConfigError, SupabaseDatabaseError) as exc:
                st.error(f"Could not load verification logs: {exc}")

else:
    st.subheader("Decision Policy, Architecture & Research Basis")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("#### Three-Way Classification Policy")
        st.markdown(
            """
            IDeve uses a deterministic, priority-ordered rule engine:

            - **GENUINE (Provisional Pass):** Authoritative active registry match for the unique ID,
              required extracted fields agree above OCR confidence thresholds, image quality is adequate,
              and no critical contradiction or unresolved warning is present.
            - **SUSPICIOUS (Manual Review Required):** ID number absent from the demo registry, record
              expired or inactive, OCR confidence insufficient, poor image quality (blur, glare, low
              resolution, heavy skew), registry unavailable, or non-conclusive visual/template warnings.
            - **FAKE (Authoritative Contradiction):** Strong, corroborated evidence of invalidity —
              specifically a high-confidence match to an explicitly **revoked** record, or a
              high-confidence **ID-to-person contradiction** where the unique ID belongs to a different
              registered person.

            **Safety Guardrails:** IDeve *never* classifies a card as FAKE solely because it is absent
            from the demo database, expired, blurred/cropped, unreadable by OCR, or flagged by a single
            visual/template heuristic.
            """
        )

    with col_p2:
        st.markdown("#### Privacy & Security Architecture")
        st.markdown(
            """
            - **Local Image & OCR Processing:** All OpenCV preprocessing, visual checks, and EasyOCR
              text extraction execute strictly on the local machine; uploaded ID card images are never
              transmitted to external services.
            - **Supabase PostgreSQL with Row Level Security (RLS):** Authoritative records (`students`,
              `issued_ids`) and privacy-safe audit entries (`verification_logs`) are stored in Supabase
              PostgreSQL with RLS enabled and anonymous (`anon`) access revoked.
            - **Backend-Only Credentials:** `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` are loaded
              exclusively from server-side `.env` variables and never hardcoded or sent to the browser.
            - **No Default Image Persistence or PII Logging:** Uploaded image bytes remain in memory
              only; `verification_logs` records SHA-256 hashes of queried IDs rather than raw OCR text
              or cardholder names.
            - **Strict Input Validation:** Uploads are checked for file extension, byte limit (10 MB),
              actual image decode integrity (Pillow `verify`), RGB channels, and minimum dimensions.
            """
        )

    st.markdown("---")
    st.markdown("#### Research Background & Future Enhancement Roadmap (FakeIDet2)")
    st.markdown(
        """
        This prototype is informed by **FakeIDet2** (*Muñoz-Haro et al., "Privacy-Aware Detection of
        Fake Identity Documents: Methodology, Benchmark, and Improved Detection Methods,"
        arXiv:2508.11716v1, August 2025*), which investigates presentation-attack detection (print,
        screen, and composite attacks) using:

        1. Privacy-aware patch extraction (`64×64` and `128×128` patches with anonymisation options),
        2. **DINOv2** patch-level visual embeddings,
        3. **AdaFace**-style representation learning with adaptive class weights, and
        4. **Multi-head self-attention (MHSA)** pooling to fuse patch embeddings into a document-level score.

        **Scope Boundary for this Prototype:** IDeve intentionally does **not** reproduce FakeIDet2's
        training pipeline, does **not** claim an untrained DINOv2 model can detect forged campus IDs,
        and does **not** extrapolate dataset-specific research benchmarks to campus cards. Instead, this
        MVP delivers a reliable, explainable OCR + institutional registry + visual quality foundation
        whose modular architecture (`ideve/`) allows a locally trained, identity-disjoint validated PAD
        module to be integrated cleanly in a future release.
        """
    )
