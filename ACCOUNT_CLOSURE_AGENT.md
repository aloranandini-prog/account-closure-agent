# 🏦 Account Closure Agent (LangGraph + Streamlit)

An intelligent checking account closure workflow built with **LangGraph** and **Streamlit**, ready for **Streamlit Community Cloud**.

## Architecture & LangGraph Features Used

1. **Structured AI Intake (`intake_triage`)** — Extracts customer name, checking account last 4 digits, tier, balance, disbursement method, urgency, and closure reason using `with_structured_output`.
2. **Multi-Branch Conditional Routing (`route_after_intake`)**:
   - Non-checking requests route to `clarify_invalid` and exit cleanly.
   - Fraud or estate/legal requests route first to `apply_security_freeze` before verification checks.
   - Standard requests proceed directly to `dispatch_checks`.
3. **4 Concurrent Parallel Verification Nodes (`dispatch_checks` → `assess_readiness`)**:
   - `check_balance_holds`: Evaluates overdrawn balances, zero balances, and high-balance (`>$5,000`) payout thresholds.
   - `check_linked_services`: Flags direct deposits, recurring bill-pay, joint-owner consent, and business signers.
   - `check_compliance_kyc`: Verifies AML/KYC/OFAC and fraud/legal freezes.
   - `evaluate_retention`: AI-powered parallel strategist that evaluates retention eligibility for fee/service complaints or high-value accounts.
4. **Bounded Self-Critique Loop (`draft_communication` ↔ `review_communication`)** — Drafts the customer notice and critiques it (1–10) up to `MAX_REWRITES=2` until quality reaches `PASS_MARK=8`.
5. **Human-in-the-Loop Workbench (`interrupt` + `Command(resume=...)`)** — Clean, low-risk closures (`<= $5,000`) close autonomously; high-balance, overdrawn, fraud/legal, joint, or retention-eligible cases pause for a banker to **Approve & Close**, **Send Retention Offer**, or **Place on Hold / Reject** (with editable notice & supervisor audit note).
6. **Persistent SQLite Checkpointing (`SqliteSaver`)** — Saves paused and completed threads across reruns and restarts.

## Run Locally

```bash
uv sync
uv run streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select repository `account-closure-agent`, branch `main`, and main file path `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click **Deploy**.
