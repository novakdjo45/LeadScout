# LeadScout 🎯

An AI-powered lead generation and copywriting outreach tool built with **Python + Streamlit**.

LeadScout uses a **hybrid 2-agent + deterministic rules** architecture so you never burn LLM tokens on duplicate or disqualified leads:

1. **Agent 1 — Discovery & Enrichment (`agents.py`)**: Searches the web (DuckDuckGo by default, or Tavily / Serper if keyed) for recently funded/growing startups and mid-tier creators, extracting public news, URLs, and Founder/Marketing contact details.
2. **Core Software Logic (`filters.py` & `storage.py` — 0 AI calls)**:
   - SQLite **Duplicate Tracker** skips seen company domains and creator handles across runs.
   - **Team-Size & In-House Filter** drops unicorns, enterprises, oversized headcounts, and companies mentioning in-house copywriters or large marketing teams.
   - **Email Verification** runs syntax regex + DNS MX lookup (`dnspython`), or uses an optional ZeroBounce/Hunter API key.
3. **Agent 2 — Copy Audit & Icebreaker (`agents.py`)**: Runs *only* on approved leads. Safely fetches the landing page / bio (`requests` + `BeautifulSoup`) and generates a specific **Copy Audit Hook** + a natural **2-Sentence Personalized Icebreaker**.

---

## Project Structure

```text
LeadScout/
├── app.py              # Streamlit UI & CRM table
├── agents.py           # Agent 1 & Agent 2 (Gemini / OpenAI / Anthropic)
├── filters.py          # Deduplication keys, exclusion rules, MX verification
├── storage.py          # SQLite persistence + JSON/CSV session export
├── requirements.txt    # Dependencies for local & Streamlit Community Cloud
├── .env.example        # Template for local API keys
├── .gitignore          # Ignores .env, *.db, .venv/, __pycache__/
└── README.md
```

---

## Run Locally

1. Open a terminal inside `LeadScout/`:
   ```bash
   cd LeadScout
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Create a local `.env` from the template (or just paste your API key directly into the Streamlit sidebar):
   ```bash
   cp .env.example .env
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```

---

## Deploy Free on Streamlit Community Cloud

1. Push the `LeadScout/` folder to a **GitHub** repository.
   - Verify `.gitignore` is active so `.env` and `*.db` are **never** uploaded to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick your repo and branch, and set **Main file path** to:
   - `app.py` (if `LeadScout/` contents are at repo root), or
   - `LeadScout/app.py` (if kept inside a subfolder).
4. Before or after deploying, open **App Settings → Secrets** and paste only the keys you want as defaults (users can still override them in the sidebar):
   ```toml
   GEMINI_API_KEY = "your-gemini-key"
   # OPENAI_API_KEY = "your-openai-key"
   # ANTHROPIC_API_KEY = "your-anthropic-key"
   # SEARCH_API_KEY = "tvly-your-optional-tavily-key"
   # EMAIL_VERIFIER_API_KEY = "your-optional-zerobounce-or-hunter-key"
   ```
5. Click **Deploy**.
   - **Tip on persistence:** Streamlit Community Cloud's local disk resets when an app sleeps or redeploys. Use **Download as CSV** or **Export Session State (JSON)** to back up your CRM and seen-leads tracker, and restore it anytime from **Import / Restore Session State (JSON)**.

---

## Notes on Models

You can change the **Model Name** directly in the sidebar without editing code:
- **Gemini** (default): `gemini-3.5-flash-lite`
- **OpenAI** (default): `gpt-6-luna` (e.g., `gpt-6.1-terra` or `gpt-5.4-mini`)
- **Anthropic** (default): `claude-haiku-5-5` (e.g., `claude-sonnet-5-6`)
