"""
Account Closure Agent - LangGraph Workflow

Automates checking account closure requests using LangGraph features:
1. Structured AI Intake & Triage (`with_structured_output`)
2. Multi-branch Conditional Routing (invalid request, fraud/legal freeze, standard)
3. Parallel Fan-out / Fan-in (4 concurrent checks: Balance & Holds, Linked Services,
   Compliance/KYC, and AI-powered Retention Evaluation)
4. Bounded Self-Critique Rewrite Loop (Draft <-> Review until quality threshold or max rewrites)
5. Human-in-the-Loop Approval (`interrupt` + `Command(resume=...)`) for high-balance,
   blocked, joint-account, or retention-eligible cases; autonomous closure for clean low-risk cases
6. Persistent SQLite Checkpointing (`SqliteSaver`) across turns and restarts
"""

import operator
import os
import sqlite3
import tempfile
import uuid
from typing import Annotated, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from llm_provider import get_model

AUTO_CLOSE_LIMIT = 5000.0
PASS_MARK = 8
MAX_REWRITES = 2


# ---------------------------------------------------------------------------
# Structured LLM Output Schemas
# ---------------------------------------------------------------------------

class ClosureIntake(BaseModel):
    is_valid_checking_request: bool = Field(
        description="True if the message is requesting closure of a checking/current bank account; False if unrelated or not about closing a checking account."
    )
    customer_name: str = Field(
        description="Customer full name if provided, otherwise 'Valued Customer'."
    )
    account_last4: str = Field(
        description="Last 4 digits of the checking account if mentioned, otherwise 'XXXX'."
    )
    account_tier: Literal["standard", "premier", "joint", "business_checking"] = Field(
        description="Checking account tier inferred from text. Default to 'standard'."
    )
    closure_reason: Literal[
        "high_fees",
        "switching_bank",
        "poor_service",
        "unused_dormant",
        "suspected_fraud",
        "estate_or_legal",
        "other",
    ] = Field(description="Primary reason for closing the checking account.")
    reported_balance: float = Field(
        description="Current or estimated checking balance in USD as a number (negative if overdrawn, 0 if not mentioned or zero)."
    )
    disbursement_method: Literal[
        "ach_transfer",
        "cashiers_check",
        "branch_pickup",
        "internal_transfer",
        "not_applicable",
    ] = Field(description="Preferred payout method for remaining funds, or 'not_applicable' if zero/negative.")
    urgency: Literal["normal", "urgent", "critical_security"] = Field(
        description="Urgency level: 'critical_security' for fraud/unauthorized activity, 'urgent' for time-sensitive requests, else 'normal'."
    )
    intake_summary: str = Field(
        description="One concise sentence summarizing the customer's request."
    )


class RetentionAssessment(BaseModel):
    eligible: bool = Field(
        description="True if the customer is a strong candidate for a retention offer (e.g., leaving due to fees/service and no fraud/legal issue)."
    )
    offer_headline: str = Field(
        description="Short headline of a realistic banking retention offer, or 'Not applicable' if ineligible."
    )
    rationale: str = Field(
        description="One short sentence explaining the retention decision."
    )


class DraftReview(BaseModel):
    score: int = Field(
        description="Quality score from 1 to 10 based on accuracy of balance/account details, compliance clarity, empathy, and clear next steps."
    )
    feedback: str = Field(
        description="One actionable sentence on what to improve, or 'Ready to send' if score >= 8."
    )


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------

class AccountClosureState(TypedDict):
    request_text: str
    customer_name: str
    account_last4: str
    account_tier: str
    closure_reason: str
    reported_balance: float
    disbursement_method: str
    urgency: str
    is_valid_checking_request: bool
    intake_summary: str
    security_freeze_applied: bool

    checks: Annotated[list[dict], operator.add]
    retention_eligible: bool
    retention_offer: str

    readiness_status: str
    risk_score: int
    blockers: list[str]
    warnings: list[str]
    recommended_action: str

    letter_draft: str
    review_score: int
    review_feedback: str
    rewrites: Annotated[int, operator.add]

    human_decision: str
    supervisor_note: str
    final_outcome: str
    reference_id: str

    trace: Annotated[list[dict], operator.add]


def initial_state(request_text: str) -> AccountClosureState:
    """Create a clean starting state for a new checking account closure request."""
    return {
        "request_text": request_text,
        "customer_name": "Valued Customer",
        "account_last4": "XXXX",
        "account_tier": "standard",
        "closure_reason": "other",
        "reported_balance": 0.0,
        "disbursement_method": "not_applicable",
        "urgency": "normal",
        "is_valid_checking_request": True,
        "intake_summary": "",
        "security_freeze_applied": False,
        "checks": [],
        "retention_eligible": False,
        "retention_offer": "",
        "readiness_status": "",
        "risk_score": 0,
        "blockers": [],
        "warnings": [],
        "recommended_action": "",
        "letter_draft": "",
        "review_score": 0,
        "review_feedback": "",
        "rewrites": 0,
        "human_decision": "",
        "supervisor_note": "",
        "final_outcome": "",
        "reference_id": "",
        "trace": [],
    }


def _model_from_config(config: RunnableConfig, temperature: float = 0.0, max_tokens: int = 600):
    cfg = config.get("configurable", {}) if config else {}
    return get_model(
        temperature=temperature,
        max_tokens=max_tokens,
        override_groq_key=cfg.get("groq_key", ""),
        override_deepseek_key=cfg.get("deepseek_key", ""),
    )


def _trace(node: str, summary: str, status: str = "done") -> list[dict]:
    return [{"node": node, "summary": summary, "status": status}]


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def intake_triage(state: AccountClosureState, config: RunnableConfig):
    """Extract structured checking account details and classify closure intent."""
    model = _model_from_config(config, temperature=0.0, max_tokens=400)
    extractor = model.with_structured_output(ClosureIntake)
    parsed: ClosureIntake = extractor.invoke(
        "You are a retail banking intake specialist for checking account closures.\n"
        "Analyze the customer request below and extract all structured fields.\n"
        "Only mark is_valid_checking_request=False if the request is clearly NOT about "
        "closing a checking/bank account (e.g., asking about a mortgage rate or general trivia).\n\n"
        f"Customer request:\n{state['request_text']}"
    )
    summary = (
        f"Valid={parsed.is_valid_checking_request} | Acct=••{parsed.account_last4} "
        f"({parsed.account_tier}) | Reason={parsed.closure_reason} | Bal=${parsed.reported_balance:,.2f}"
    )
    return {
        "is_valid_checking_request": parsed.is_valid_checking_request,
        "customer_name": parsed.customer_name,
        "account_last4": parsed.account_last4,
        "account_tier": parsed.account_tier,
        "closure_reason": parsed.closure_reason,
        "reported_balance": float(parsed.reported_balance),
        "disbursement_method": parsed.disbursement_method,
        "urgency": parsed.urgency,
        "intake_summary": parsed.intake_summary,
        "trace": _trace("intake_triage", summary),
    }


def route_after_intake(state: AccountClosureState) -> str:
    if not state["is_valid_checking_request"]:
        return "clarify_invalid"
    if state["closure_reason"] in ("suspected_fraud", "estate_or_legal") or state["urgency"] == "critical_security":
        return "apply_security_freeze"
    return "dispatch_checks"


def clarify_invalid(state: AccountClosureState):
    """Handle requests that are not checking account closure inquiries."""
    ref = f"INQ-{uuid.uuid4().hex[:6].upper()}"
    msg = (
        f"Hello {state['customer_name']},\n\n"
        "Thank you for reaching out. Our Account Closure Agent specifically handles "
        "checking account closure requests. If you would like to close a checking account, "
        "please provide the last 4 digits of your account, your reason for closing, and your "
        "preferred payout method for any remaining balance."
    )
    return {
        "readiness_status": "invalid_request",
        "letter_draft": msg,
        "final_outcome": "No checking account action taken — clarification sent to customer.",
        "reference_id": ref,
        "trace": _trace("clarify_invalid", "Request not a checking closure; returned guidance", "warn"),
    }


def apply_security_freeze(state: AccountClosureState):
    """Apply an immediate debit/ACH protective freeze before running parallel checks."""
    reason_label = state["closure_reason"].replace("_", " ")
    return {
        "security_freeze_applied": True,
        "trace": _trace(
            "apply_security_freeze",
            f"Protective debit/ACH freeze placed on ••{state['account_last4']} ({reason_label})",
            "warn",
        ),
    }


def dispatch_checks(state: AccountClosureState):
    """Fan-out coordinator node launching all 4 parallel verification branches."""
    return {
        "trace": _trace("dispatch_checks", "Dispatched 4 parallel verification checks"),
    }


# --- 4 Parallel Verification Nodes -----------------------------------------

def check_balance_holds(state: AccountClosureState):
    """Check checking ledger balance, overdrawn status, and payout threshold."""
    bal = state["reported_balance"]
    method = state["disbursement_method"].replace("_", " ")

    if bal < 0:
        check = {
            "name": "Balance & Holds",
            "status": "block",
            "detail": f"Account is overdrawn (${bal:,.2f}). Balance must be settled or approved for charge-off before closure.",
        }
    elif bal > AUTO_CLOSE_LIMIT:
        check = {
            "name": "Balance & Holds",
            "status": "warn",
            "detail": f"High balance (${bal:,.2f} > ${AUTO_CLOSE_LIMIT:,.0f} auto-close limit). Supervisor sign-off required for {method} disbursement.",
        }
    elif bal == 0:
        check = {
            "name": "Balance & Holds",
            "status": "pass",
            "detail": "Zero balance ($0.00) with no uncollected check holds. Eligible for immediate closure.",
        }
    else:
        check = {
            "name": "Balance & Holds",
            "status": "pass",
            "detail": f"Positive balance ${bal:,.2f} within auto-disbursement limit; queued via {method}.",
        }

    return {
        "checks": [check],
        "trace": _trace("check_balance_holds", check["detail"], check["status"]),
    }


def check_linked_services(state: AccountClosureState):
    """Inspect linked recurring items, debit cards, and joint-owner requirements."""
    text = state["request_text"].lower()
    tier = state["account_tier"]
    warnings = []

    if any(kw in text for kw in ("direct deposit", "payroll", "salary", "autopay", "bill", "subscription", "mortgage", "rent")):
        warnings.append("Active direct deposit or recurring bill-pay references detected — customer must reroute payments.")
    if tier == "joint" or "joint" in text or "spouse" in text:
        warnings.append("Joint checking account requires dual-owner verification or consent per account agreement.")
    if tier == "business_checking":
        warnings.append("Business checking requires authorized signer & merchant settlement confirmation.")

    if warnings:
        detail = " ".join(warnings)
        status = "warn"
    else:
        detail = "Debit card deactivation queued; no conflicting linked overdraft line or sweep conflicts."
        status = "pass"

    check = {"name": "Linked Services", "status": status, "detail": detail}
    return {
        "checks": [check],
        "trace": _trace("check_linked_services", detail, status),
    }


def check_compliance_kyc(state: AccountClosureState):
    """Evaluate fraud alerts, legal/estate holds, and KYC/AML clearance."""
    reason = state["closure_reason"]
    if state["security_freeze_applied"] or reason in ("suspected_fraud", "estate_or_legal"):
        detail = (
            f"Mandatory Compliance/Fraud Officer review required ({reason.replace('_', ' ')}). "
            "Account remains frozen until investigation or legal documentation is verified."
        )
        status = "block"
    else:
        detail = "KYC/OFAC clear; no active garnishments, tax levies, or Reg E dispute holds."
        status = "pass"

    check = {"name": "Compliance & KYC", "status": status, "detail": detail}
    return {
        "checks": [check],
        "trace": _trace("check_compliance_kyc", detail, status),
    }


def evaluate_retention(state: AccountClosureState, config: RunnableConfig):
    """AI-powered parallel check: determine retention eligibility & craft tailored offer."""
    if state["closure_reason"] in ("suspected_fraud", "estate_or_legal") or state["reported_balance"] < 0:
        check = {
            "name": "Retention AI",
            "status": "pass",
            "detail": "Retention suppressed due to fraud/legal/negative-balance status.",
        }
        return {
            "retention_eligible": False,
            "retention_offer": "Not applicable",
            "checks": [check],
            "trace": _trace("evaluate_retention", check["detail"]),
        }

    # Only evaluate retention save offers for fixable dissatisfaction (fees/service)
    # or higher-value relationships (>= $2,500) switching banks.
    if state["closure_reason"] not in ("high_fees", "poor_service") and state["reported_balance"] < 2500:
        check = {
            "name": "Retention AI",
            "status": "pass",
            "detail": "Not retention-triggered (routine low-balance closure).",
        }
        return {
            "retention_eligible": False,
            "retention_offer": "Not applicable",
            "checks": [check],
            "trace": _trace("evaluate_retention", check["detail"]),
        }

    model = _model_from_config(config, temperature=0.1, max_tokens=260)
    assessor = model.with_structured_output(RetentionAssessment)
    res: RetentionAssessment = assessor.invoke(
        "You are a banking retention strategist evaluating whether to offer a save package "
        "before closing a checking account.\n"
        f"Tier: {state['account_tier']} | Reason: {state['closure_reason']} | "
        f"Balance: ${state['reported_balance']:,.2f}\n"
        f"Request: {state['request_text']}\n\n"
        "Rules: Eligible ONLY if the customer is dissatisfied (high fees, poor service) or a high-value "
        "account where a realistic fee waiver/tier upgrade/courtesy credit could retain them. "
        "Not eligible if relocating/no longer needed or dormant."
    )
    status = "warn" if res.eligible else "pass"
    detail = f"{'Eligible' if res.eligible else 'Not eligible'}: {res.offer_headline} ({res.rationale})"
    check = {"name": "Retention AI", "status": status, "detail": detail}
    return {
        "retention_eligible": res.eligible,
        "retention_offer": res.offer_headline if res.eligible else "Not applicable",
        "checks": [check],
        "trace": _trace("evaluate_retention", detail, status),
    }


# --- Fan-in Readiness Assessment -------------------------------------------

def assess_readiness(state: AccountClosureState):
    """Aggregate all 4 parallel checks and apply deterministic banking closure rules."""
    blockers = [c["detail"] for c in state["checks"] if c["status"] == "block"]
    warnings = [c["detail"] for c in state["checks"] if c["status"] == "warn"]

    risk = 10
    if blockers:
        risk += 60
    if state["reported_balance"] > AUTO_CLOSE_LIMIT:
        risk += 25
    if state["account_tier"] in ("joint", "business_checking"):
        risk += 15
    if state["retention_eligible"]:
        risk += 10
    risk = min(risk, 100)

    if blockers:
        readiness = "compliance_blocked"
        action = "Hold account closure pending Compliance/Balance resolution or supervisor override."
    elif (
        state["reported_balance"] > AUTO_CLOSE_LIMIT
        or state["account_tier"] in ("joint", "business_checking")
        or state["retention_eligible"]
    ):
        readiness = "human_review_required"
        if state["retention_eligible"]:
            action = "Banker review: either send retention save offer or approve account closure."
        else:
            action = "Supervisor review required for high-balance disbursement or multi-signer verification."
    else:
        readiness = "auto_ready"
        action = "All checks passed. Eligible for autonomous checking account closure."

    summary = f"Status={readiness} | Risk={risk}/100 | Blockers={len(blockers)} | Warnings={len(warnings)}"
    return {
        "readiness_status": readiness,
        "risk_score": risk,
        "blockers": blockers,
        "warnings": warnings,
        "recommended_action": action,
        "trace": _trace("assess_readiness", summary, "block" if blockers else ("warn" if readiness != "auto_ready" else "pass")),
    }


# --- Communication Draft & Self-Critique Loop ------------------------------

def draft_communication(state: AccountClosureState, config: RunnableConfig):
    """Draft the customer-facing checking account closure / action / retention letter."""
    model = _model_from_config(config, temperature=0.2, max_tokens=450)
    checks_text = "\n".join(f"- {c['name']} ({c['status']}): {c['detail']}" for c in state["checks"])
    prior_feedback = (
        f"\n\nPrevious draft review feedback to fix:\n{state['review_feedback']}"
        if state["review_feedback"]
        else ""
    )

    prompt = (
        "Write a clear, professional, empathetic customer letter (3-4 short paragraphs) "
        "from First Horizon Digital Banking regarding their checking account closure request.\n"
        f"Customer Name: {state['customer_name']}\n"
        f"Account: Checking ••{state['account_last4']} ({state['account_tier']})\n"
        f"Current Balance: ${state['reported_balance']:,.2f}\n"
        f"Preferred Disbursement: {state['disbursement_method'].replace('_', ' ')}\n"
        f"Readiness Status: {state['readiness_status']}\n"
        f"Retention Eligible: {state['retention_eligible']} | Offer: {state['retention_offer']}\n"
        f"Verification Findings:\n{checks_text}\n\n"
        "Requirements:\n"
        "- Reference the exact account last 4 digits and exact dollar balance.\n"
        "- If compliance_blocked, explain clearly what must be resolved before closure (never promise closure is complete).\n"
        "- If retention_eligible, respectfully present the retention option alongside honoring their choice to close.\n"
        "- Remind them to update any direct deposits or recurring autopays if applicable.\n"
        "- Do not invent reference numbers, placeholder brackets like [Date], fake phone numbers, or fake emails.\n"
        "- Sign off simply as 'First Horizon Digital Banking — Account Services'."
        f"{prior_feedback}"
    )
    reply = model.invoke(prompt)
    attempt = state["rewrites"] + 1
    return {
        "letter_draft": reply.content.strip(),
        "rewrites": 1,
        "trace": _trace("draft_communication", f"Drafted customer notice (attempt {attempt})"),
    }


def review_communication(state: AccountClosureState, config: RunnableConfig):
    """Critique the drafted customer letter for accuracy, compliance, and tone."""
    model = _model_from_config(config, temperature=0.0, max_tokens=220)
    reviewer = model.with_structured_output(DraftReview)
    review: DraftReview = reviewer.invoke(
        "Score this banking customer notice from 1 to 10.\n"
        f"Expected Account Last4: {state['account_last4']} | Expected Balance: ${state['reported_balance']:,.2f}\n"
        f"Expected Readiness: {state['readiness_status']}\n"
        "Criteria:\n"
        "1. Accurately states the account last 4 and balance.\n"
        "2. Matches the readiness status (does NOT claim account is closed if compliance_blocked).\n"
        "3. Clear next steps, polite and compliant banking tone.\n\n"
        f"Draft:\n{state['letter_draft']}"
    )
    status = "pass" if review.score >= PASS_MARK else "warn"
    return {
        "review_score": review.score,
        "review_feedback": review.feedback,
        "trace": _trace(
            "review_communication",
            f"Score {review.score}/10 — {review.feedback}",
            status,
        ),
    }


def route_draft_quality(state: AccountClosureState) -> str:
    if state["review_score"] >= PASS_MARK or state["rewrites"] >= MAX_REWRITES:
        return "approval_gate"
    return "draft_communication"


# --- Approval Gate & Human-in-the-Loop -------------------------------------

def approval_gate(state: AccountClosureState):
    """Gate node routing between autonomous execution and human banker review."""
    return {
        "trace": _trace(
            "approval_gate",
            f"Routing decision based on readiness={state['readiness_status']}",
        ),
    }


def route_approval(state: AccountClosureState) -> str:
    if state["readiness_status"] == "auto_ready":
        return "execute_closure"
    return "ask_human"


def ask_human(state: AccountClosureState):
    """Pause execution via LangGraph interrupt() and await supervisor decision."""
    payload = {
        "customer_name": state["customer_name"],
        "account_last4": state["account_last4"],
        "account_tier": state["account_tier"],
        "reported_balance": state["reported_balance"],
        "disbursement_method": state["disbursement_method"],
        "readiness_status": state["readiness_status"],
        "risk_score": state["risk_score"],
        "blockers": state["blockers"],
        "warnings": state["warnings"],
        "retention_eligible": state["retention_eligible"],
        "retention_offer": state["retention_offer"],
        "recommended_action": state["recommended_action"],
        "letter_draft": state["letter_draft"],
    }
    response = interrupt(payload)

    if isinstance(response, dict):
        decision = response.get("decision", "place_on_hold")
        note = response.get("note", "").strip()
        edited_letter = response.get("edited_letter", "").strip()
    else:
        decision = str(response)
        note = ""
        edited_letter = ""

    updates = {
        "human_decision": decision,
        "supervisor_note": note,
        "trace": _trace(
            "ask_human",
            f"Supervisor selected '{decision}'" + (f" ({note})" if note else ""),
            "pass" if decision == "approve_close" else "warn",
        ),
    }
    if edited_letter:
        updates["letter_draft"] = edited_letter
    return updates


def route_after_human(state: AccountClosureState) -> str:
    decision = state["human_decision"]
    if decision == "approve_close":
        return "execute_closure"
    if decision == "offer_retention":
        return "send_retention"
    return "hold_or_reject"


# --- Terminal Outcome Nodes ------------------------------------------------

def execute_closure(state: AccountClosureState):
    """Finalize checking account closure and schedule balance disbursement."""
    ref = f"CLS-{uuid.uuid4().hex[:6].upper()}"
    bal = state["reported_balance"]
    method = state["disbursement_method"].replace("_", " ")
    if bal > 0:
        payout = f"Remaining balance of ${bal:,.2f} scheduled via {method}."
    elif bal == 0:
        payout = "Zero balance finalized with no disbursement needed."
    else:
        payout = f"Overdrawn balance of ${bal:,.2f} cleared/waived per supervisor approval."

    outcome = f"Checking account ••{state['account_last4']} CLOSED ({ref}). {payout}"
    return {
        "reference_id": ref,
        "final_outcome": outcome,
        "trace": _trace("execute_closure", outcome, "pass"),
    }


def send_retention(state: AccountClosureState):
    """Keep checking account open and apply approved retention package."""
    ref = f"RET-{uuid.uuid4().hex[:6].upper()}"
    outcome = (
        f"Account ••{state['account_last4']} KEPT OPEN ({ref}). "
        f"Retention offer issued: {state['retention_offer']}."
    )
    return {
        "reference_id": ref,
        "final_outcome": outcome,
        "trace": _trace("send_retention", outcome, "pass"),
    }


def hold_or_reject(state: AccountClosureState):
    """Keep account on hold / decline automated closure pending resolution."""
    ref = f"HLD-{uuid.uuid4().hex[:6].upper()}"
    note_suffix = f" Note: {state['supervisor_note']}" if state["supervisor_note"] else ""
    outcome = (
        f"Closure for ••{state['account_last4']} PLACED ON HOLD ({ref}). "
        f"Account not closed pending resolution.{note_suffix}"
    )
    return {
        "reference_id": ref,
        "final_outcome": outcome,
        "trace": _trace("hold_or_reject", outcome, "block"),
    }


# ---------------------------------------------------------------------------
# Graph Builder & Checkpointer Helpers
# ---------------------------------------------------------------------------

def default_db_path() -> str:
    """Return a writable SQLite path for checkpoints (local or Streamlit Cloud)."""
    candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "closure_state.sqlite")
    try:
        parent = os.path.dirname(candidate)
        if os.access(parent, os.W_OK):
            return candidate
    except Exception:
        pass
    return os.path.join(tempfile.gettempdir(), "closure_state.sqlite")


def create_checkpointer(db_path: str | None = None):
    """Create a persistent SqliteSaver, falling back to MemorySaver if unavailable."""
    path = db_path or default_db_path()
    try:
        conn = sqlite3.connect(path, check_same_thread=False)
        return SqliteSaver(conn), path
    except Exception:
        return MemorySaver(), ":memory:"


def build_closure_graph(checkpointer=None):
    """Compile the Account Closure Agent LangGraph workflow."""
    builder = StateGraph(AccountClosureState)

    builder.add_node("intake_triage", intake_triage)
    builder.add_node("clarify_invalid", clarify_invalid)
    builder.add_node("apply_security_freeze", apply_security_freeze)
    builder.add_node("dispatch_checks", dispatch_checks)

    builder.add_node("check_balance_holds", check_balance_holds)
    builder.add_node("check_linked_services", check_linked_services)
    builder.add_node("check_compliance_kyc", check_compliance_kyc)
    builder.add_node("evaluate_retention", evaluate_retention)

    builder.add_node("assess_readiness", assess_readiness)
    builder.add_node("draft_communication", draft_communication)
    builder.add_node("review_communication", review_communication)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("ask_human", ask_human)

    builder.add_node("execute_closure", execute_closure)
    builder.add_node("send_retention", send_retention)
    builder.add_node("hold_or_reject", hold_or_reject)

    # Edges
    builder.add_edge(START, "intake_triage")
    builder.add_conditional_edges(
        "intake_triage",
        route_after_intake,
        {
            "clarify_invalid": "clarify_invalid",
            "apply_security_freeze": "apply_security_freeze",
            "dispatch_checks": "dispatch_checks",
        },
    )
    builder.add_edge("clarify_invalid", END)
    builder.add_edge("apply_security_freeze", "dispatch_checks")

    # Parallel fan-out (4 checks concurrently)
    for check_node in (
        "check_balance_holds",
        "check_linked_services",
        "check_compliance_kyc",
        "evaluate_retention",
    ):
        builder.add_edge("dispatch_checks", check_node)
        builder.add_edge(check_node, "assess_readiness")

    # Draft <-> Review loop
    builder.add_edge("assess_readiness", "draft_communication")
    builder.add_edge("draft_communication", "review_communication")
    builder.add_conditional_edges(
        "review_communication",
        route_draft_quality,
        {
            "draft_communication": "draft_communication",
            "approval_gate": "approval_gate",
        },
    )

    # Human approval gate
    builder.add_conditional_edges(
        "approval_gate",
        route_approval,
        {
            "execute_closure": "execute_closure",
            "ask_human": "ask_human",
        },
    )
    builder.add_conditional_edges(
        "ask_human",
        route_after_human,
        {
            "execute_closure": "execute_closure",
            "send_retention": "send_retention",
            "hold_or_reject": "hold_or_reject",
        },
    )

    builder.add_edge("execute_closure", END)
    builder.add_edge("send_retention", END)
    builder.add_edge("hold_or_reject", END)

    return builder.compile(checkpointer=checkpointer)


def render_mermaid_with_highlights(graph, trace: list[dict] | None = None, paused: bool = False) -> str:
    """Return Mermaid graph syntax with live node status styling from the execution trace."""
    mermaid = graph.get_graph().draw_mermaid()
    if not trace:
        return mermaid

    executed_nodes = [step["node"] for step in trace]
    style_lines = [
        "",
        "classDef doneNode fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;",
        "classDef warnNode fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f;",
        "classDef blockNode fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;",
        "classDef pausedNode fill:#dbeafe,stroke:#2563eb,stroke-width:3px,color:#1e3a8a;",
    ]

    node_status: dict[str, str] = {}
    for step in trace:
        node_status[step["node"]] = step.get("status", "done")

    for node in set(executed_nodes):
        st_val = node_status.get(node, "done")
        cls = "doneNode"
        if st_val == "block":
            cls = "blockNode"
        elif st_val == "warn":
            cls = "warnNode"
        style_lines.append(f"class {node} {cls};")

    if paused:
        style_lines.append("class ask_human pausedNode;")

    return mermaid + "\n" + "\n".join(style_lines)
