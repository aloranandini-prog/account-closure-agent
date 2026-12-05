"""
Account Closure Agent - Streamlit Application (Streamlit Cloud Ready)

An intelligent checking account closure workflow powered by LangGraph:
- AI Intake & Structured Extraction
- Conditional Security Freeze Routing
- 4 Concurrent Parallel Verification Nodes (Balance, Linked Services, Compliance/KYC, Retention AI)
- Bounded Self-Critique Letter Drafting Loop
- Human-in-the-Loop Supervisor Workbench (`interrupt` + `Command(resume=...)`)
- Persistent SQLite Checkpointing (`SqliteSaver`)
"""

import html
import sqlite3
import uuid

import streamlit as st
import streamlit.components.v1 as components
from langgraph.types import Command

from account_closure_graph import (
    AUTO_CLOSE_LIMIT,
    MAX_REWRITES,
    PASS_MARK,
    build_closure_graph,
    create_checkpointer,
    initial_state,
    render_mermaid_with_highlights,
)
from llm_provider import which_provider

st.set_page_config(
    page_title="Account Closure Agent",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sample Checking Account Closure Scenarios
# ---------------------------------------------------------------------------

SCENARIOS = {
    "Auto-Close ($1,250)": (
        "Hi, I'm Maya Lin. Please close my standard checking account ending in 4821. "
        "I'm moving to another city and switching banks. My current balance is $1,250 "
        "and I'd like it sent via ACH transfer. No direct deposits left on it."
    ),
    "High-Balance ($18,400)": (
        "Hello, this is David Morales. Please close my premier checking account ending in 9034 "
        "because I'm consolidating finances. The balance is $18,400 — please issue a cashier's check. "
        "Note that my payroll direct deposit was recently moved."
    ),
    "Retention Candidate ($3,200)": (
        "I'm Priya Nair and I want to close my checking account ending in 7712 immediately. "
        "I'm tired of paying the $15 monthly maintenance fee and getting poor branch service. "
        "My balance is $3,200 and I want an ACH transfer out."
    ),
    "Overdrawn Account (-$145.50)": (
        "Hi, I'm Alex Carter. Please close my checking account ending in 2190. "
        "I know the balance is currently -$145.50 from an overdraft fee, I just want it closed."
    ),
    "Suspected Fraud ($4,100)": (
        "URGENT: This is Elena Rostova. Someone made unauthorized debit card transactions on my "
        "checking account ending in 6605! Close the account right away and protect my remaining $4,100."
    ),
    "Non-Checking Inquiry": (
        "Hi, what are your current 30-year fixed mortgage refinance interest rates?"
    ),
}


# ---------------------------------------------------------------------------
# Cached Graph & Persistence Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def get_runtime():
    checkpointer, db_path = create_checkpointer()
    graph = build_closure_graph(checkpointer=checkpointer)
    return graph, db_path


def list_saved_threads(db_path: str) -> list[str]:
    """Read known thread IDs from the SQLite checkpointer store."""
    if not db_path or db_path == ":memory:":
        return []
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        )
        if not cur.fetchone():
            conn.close()
            return []
        cur.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 20")
        rows = [r[0] for r in cur.fetchall()]
        conn.close()
        return rows
    except Exception:
        return []


def render_mermaid_diagram(mermaid_code: str, height: int = 620):
    """Render a Mermaid flowchart inline in Streamlit without external PNG APIs."""
    escaped = html.escape(mermaid_code)
    html_doc = f"""
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="utf-8" />
        <style>
          body {{
            margin: 0;
            padding: 8px;
            background: #ffffff;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          }}
          .mermaid {{
            display: flex;
            justify-content: center;
          }}
          .mermaid svg {{
            max-width: 100%;
            height: auto !important;
          }}
        </style>
      </head>
      <body>
        <pre class="mermaid">{escaped}</pre>
        <script type="module">
          import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
          mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});
        </script>
      </body>
    </html>
    """
    if hasattr(st, "iframe"):
        st.iframe(html_doc, height=height)
    else:
        components.html(html_doc, height=height, scrolling=True)


def status_badge(status: str) -> str:
    return {
        "pass": "✅ Pass",
        "done": "✅ Done",
        "warn": "⚠️ Review",
        "block": "🛑 Blocked",
    }.get(status, "• Step")


# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

graph, db_path = get_runtime()

if "active_thread_id" not in st.session_state:
    st.session_state.active_thread_id = None
if "request_draft" not in st.session_state:
    st.session_state.request_draft = SCENARIOS["Auto-Close ($1,250)"]
if "override_groq_key" not in st.session_state:
    st.session_state.override_groq_key = ""
if "override_deepseek_key" not in st.session_state:
    st.session_state.override_deepseek_key = ""


def run_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "groq_key": st.session_state.override_groq_key,
            "deepseek_key": st.session_state.override_deepseek_key,
        }
    }


# ---------------------------------------------------------------------------
# Sidebar: Provider, Policy & Saved Cases
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🏦 Agent Controls")

    provider = which_provider(
        st.session_state.override_groq_key,
        st.session_state.override_deepseek_key,
    )
    if provider == "none":
        st.error("No LLM API key detected. Configure `secrets.toml` or enter one below.")
    else:
        st.success(f"LLM Provider: **{provider}**")

    with st.expander("API Key Override (Session Only)", expanded=(provider == "none")):
        st.caption("Reads Streamlit `secrets.toml` or `.env` automatically. Use this only to override.")
        groq_in = st.text_input("Groq API Key", type="password", value=st.session_state.override_groq_key)
        deepseek_in = st.text_input("DeepSeek API Key", type="password", value=st.session_state.override_deepseek_key)
        st.session_state.override_groq_key = groq_in.strip()
        st.session_state.override_deepseek_key = deepseek_in.strip()

    st.divider()
    st.subheader("📋 Banking Policy Rules")
    st.markdown(
        f"- **Auto-Close Limit:** `${AUTO_CLOSE_LIMIT:,.0f}`\n"
        f"- **Draft Quality Target:** `{PASS_MARK}/10` (max `{MAX_REWRITES}` drafts)\n"
        "- **Parallel Checks:** 4 concurrent nodes\n"
        "- **Human Escalation:** High balance, negative balance, fraud/legal, joint account, or retention eligible"
    )

    st.divider()
    st.subheader("🗂️ Saved Case Threads")
    if st.button("➕ New Closure Case", use_container_width=True):
        st.session_state.active_thread_id = None
        st.rerun()

    saved_ids = list_saved_threads(db_path)
    if saved_ids:
        for tid in saved_ids:
            snap = graph.get_state(run_config(tid))
            vals = snap.values or {}
            cust = vals.get("customer_name", "Unknown")
            acct = vals.get("account_last4", "XXXX")
            is_paused = bool(snap.next)
            icon = "⏸️" if is_paused else ("✅" if vals.get("final_outcome") else "📄")
            label = f"{icon} {cust} (••{acct}) — `{tid}`"
            if st.button(label, key=f"load_{tid}", use_container_width=True):
                st.session_state.active_thread_id = tid
                st.rerun()
    else:
        st.caption("No persisted cases yet.")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🏦 Account Closure Agent")
st.caption(
    "Intelligent LangGraph checking account closure automation — AI intake routing, "
    "4 parallel verification checks, self-critique letter drafting, persistent SQLite checkpointing, "
    "and human-in-the-loop supervisor workbench."
)

# ---------------------------------------------------------------------------
# Main Columns
# ---------------------------------------------------------------------------

col_workbench, col_graph = st.columns([1.25, 1.0], gap="large")

current_values = None
is_paused = False
interrupt_payload = None

if st.session_state.active_thread_id:
    snap = graph.get_state(run_config(st.session_state.active_thread_id))
    current_values = snap.values if snap and snap.values else None
    is_paused = bool(snap and snap.next)
    if snap and snap.tasks:
        for t in snap.tasks:
            if getattr(t, "interrupts", None):
                interrupt_payload = t.interrupts[0].value
                break

with col_workbench:
    st.subheader("1. Submit Checking Account Closure Request")

    # Scenario Quick-Load Buttons
    btn_cols = st.columns(3)
    scenario_keys = list(SCENARIOS.keys())
    for idx, name in enumerate(scenario_keys):
        with btn_cols[idx % 3]:
            if st.button(name, key=f"sc_{idx}", use_container_width=True):
                st.session_state.request_draft = SCENARIOS[name]
                st.rerun()

    request_text = st.text_area(
        "Customer Request",
        value=st.session_state.request_draft,
        height=115,
        placeholder="Describe the checking account closure request (customer name, account last 4 digits, balance, reason, disbursement preference)...",
    )
    st.session_state.request_draft = request_text

    submit_disabled = provider == "none" or not request_text.strip()
    if st.button("🚀 Run Account Closure Agent", type="primary", disabled=submit_disabled, use_container_width=True):
        new_thread = f"closure-{uuid.uuid4().hex[:6]}"
        with st.spinner("Running LangGraph intake, parallel checks, and letter review..."):
            try:
                graph.invoke(initial_state(request_text.strip()), run_config(new_thread))
                st.session_state.active_thread_id = new_thread
                st.rerun()
            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")

    # -----------------------------------------------------------------------
    # Active Case Output & Human-in-the-Loop Workbench
    # -----------------------------------------------------------------------
    if current_values:
        st.divider()
        tid = st.session_state.active_thread_id
        st.subheader(f"2. Case Workspace (`{tid}`)")

        # Status Banner
        if is_paused:
            st.warning(
                "⏸️ **Paused at Human Approval Gate** — The workflow checkpointed its state "
                "and is waiting for a banker/supervisor decision."
            )
        elif current_values.get("final_outcome"):
            ref = current_values.get("reference_id", "")
            if ref.startswith("CLS-"):
                st.success(f"✅ **Completed:** {current_values['final_outcome']}")
            elif ref.startswith("RET-"):
                st.info(f"🤝 **Retained:** {current_values['final_outcome']}")
            elif ref.startswith("HLD-"):
                st.error(f"🛑 **On Hold:** {current_values['final_outcome']}")
            else:
                st.info(f"ℹ️ **Processed:** {current_values['final_outcome']}")

        # Key Extracted Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Account", f"••{current_values.get('account_last4', 'XXXX')}")
        m2.metric("Balance", f"${current_values.get('reported_balance', 0.0):,.2f}")
        m3.metric("Risk Score", f"{current_values.get('risk_score', 0)}/100")
        m4.metric("Draft Quality", f"{current_values.get('review_score', 0)}/10")

        st.markdown(
            f"**Customer:** {current_values.get('customer_name')}  |  "
            f"**Tier:** `{current_values.get('account_tier')}`  |  "
            f"**Reason:** `{current_values.get('closure_reason')}`  |  "
            f"**Payout:** `{current_values.get('disbursement_method')}`"
        )
        if current_values.get("security_freeze_applied"):
            st.error("🔒 **Security Freeze Applied:** Protective debit/ACH freeze placed immediately at intake.")

        # Parallel Verification Cards
        checks = current_values.get("checks", [])
        if checks:
            st.markdown("#### 4 Parallel Verification Checks")
            c_cols = st.columns(2)
            for idx, chk in enumerate(checks):
                with c_cols[idx % 2]:
                    with st.container(border=True):
                        st.markdown(f"**{chk['name']}** — {status_badge(chk['status'])}")
                        st.caption(chk["detail"])

        # Human Approval Workbench (when paused at interrupt)
        if is_paused and interrupt_payload:
            st.markdown("#### 🧑‍💼 Supervisor Approval Workbench")
            with st.container(border=True):
                st.markdown(f"**Recommended Action:** {interrupt_payload.get('recommended_action', '')}")
                if interrupt_payload.get("retention_eligible"):
                    st.info(f"💡 **Retention Offer Available:** {interrupt_payload.get('retention_offer')}")

                edited_letter = st.text_area(
                    "Customer Notice Draft (editable before sending)",
                    value=interrupt_payload.get("letter_draft", current_values.get("letter_draft", "")),
                    height=180,
                    key=f"edit_letter_{tid}",
                )
                supervisor_note = st.text_input(
                    "Supervisor Audit Note (optional)",
                    placeholder="e.g., Verified caller ID and approved high-balance ACH payout",
                    key=f"note_{tid}",
                )

                b1, b2, b3 = st.columns(3)
                if b1.button("✅ Approve & Close Account", type="primary", use_container_width=True):
                    with st.spinner("Resuming graph from checkpoint..."):
                        graph.invoke(
                            Command(
                                resume={
                                    "decision": "approve_close",
                                    "note": supervisor_note,
                                    "edited_letter": edited_letter,
                                }
                            ),
                            run_config(tid),
                        )
                    st.rerun()

                if b2.button("🤝 Send Retention Offer", use_container_width=True):
                    with st.spinner("Resuming graph with retention package..."):
                        graph.invoke(
                            Command(
                                resume={
                                    "decision": "offer_retention",
                                    "note": supervisor_note,
                                    "edited_letter": edited_letter,
                                }
                            ),
                            run_config(tid),
                        )
                    st.rerun()

                if b3.button("🛑 Place on Hold / Reject", use_container_width=True):
                    with st.spinner("Resuming graph and placing hold..."):
                        graph.invoke(
                            Command(
                                resume={
                                    "decision": "place_on_hold",
                                    "note": supervisor_note,
                                    "edited_letter": edited_letter,
                                }
                            ),
                            run_config(tid),
                        )
                    st.rerun()

        # Final Customer Notice (when not paused)
        elif current_values.get("letter_draft"):
            st.markdown("#### ✉️ Customer Communication")
            st.text_area(
                f"Final Notice (Reviewed {current_values.get('rewrites', 1)}x, Score {current_values.get('review_score', 0)}/10)",
                value=current_values["letter_draft"],
                height=190,
                disabled=True,
            )

        # Execution Trace
        trace = current_values.get("trace", [])
        if trace:
            with st.expander(f"🔎 LangGraph Execution Trace ({len(trace)} steps)", expanded=False):
                for idx, step in enumerate(trace, start=1):
                    st.markdown(
                        f"**{idx}. `{step['node']}`** ({status_badge(step.get('status', 'done'))}) — {step['summary']}"
                    )

with col_graph:
    st.subheader("Live LangGraph Workflow")
    st.caption("Green = Completed | Amber = Warning/Retention | Red = Blocked | Blue = Paused for Human")
    trace_for_diagram = current_values.get("trace", []) if current_values else []
    mermaid_src = render_mermaid_with_highlights(graph, trace_for_diagram, paused=is_paused)
    render_mermaid_diagram(mermaid_src, height=690)
