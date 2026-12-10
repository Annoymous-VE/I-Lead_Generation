# V7 Lead Generation Pipeline

Automated lead generation pipeline using CrewAI, Gemini (primary), Groq (fallback), and DuckDuckGo search.

## Workflow

1. **Search** — Finds companies with active hiring/buying signals.
2. **Scoring** — Enriches leads and scores them across 7 criteria (`d1`–`d7`) into `KEEP`, `HOLD`, or `REJECT`.
3. **Verification** — Deterministically verifies `KEEP` leads.
4. **Outreach** — Drafts multi-channel outreach (`draft_subject`/`draft_body`, `dm_variant`, `call_opener`) gated for human approval (`PENDING_HUMAN_APPROVAL`).

## How to Run

From the `backend` directory:

```powershell
cd backend
uv sync
uv run python run_pipeline.py
```

Useful options:
- `uv run python run_pipeline.py --skip-dedup --limit 5` — quick test run
- `uv run python run_pipeline.py --from-stage outreach --to-stage outreach --skip-dedup` — re-run outreach only

## Output & Logs

- **Cumulative lead sheet:** `backend/output/daily_leads.csv`
- **Current run sheet:** `backend/output/today_rows.csv`
- **Full JSON output (including `dm_variant` & `call_opener`):** `backend/output/latest_outreach.json`
- **Run logs:** `backend/logs/`
