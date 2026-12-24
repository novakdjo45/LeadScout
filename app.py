"""LeadScout — AI-powered lead generation & copywriting outreach tool (Streamlit app).

Hybrid architecture:
- Agent 1 discovers & enriches raw candidates via web search (Tavily / Serper / DuckDuckGo).
- Deterministic Python filters remove duplicates, oversized/unicorn/in-house-copy teams,
  and validate emails (DNS MX or optional verifier API) BEFORE Agent 2 runs.
- Agent 2 audits approved landing pages/bios and writes 2-sentence personalized icebreakers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

try:
    from agents import (
        DEFAULT_MODELS,
        LLMClient,
        PageSnapshot,
        enrich_lead_contact,
        fetch_page_snapshot,
        fill_missing_reasons,
        run_copy_audit_agent,
        run_discovery_agent,
    )
    from filters import (
        DuplicateTracker,
        FilterRules,
        build_contact_dedup_key,
        build_dedup_key,
        evaluate_exclusions,
        has_known_founder_contact,
        is_valid_official_url,
        verify_email,
    )
    from storage import CRM_STATUSES, LeadStorage
except ImportError:
    import importlib
    import storage as _storage_mod
    import filters as _filters_mod
    import agents as _agents_mod

    importlib.reload(_storage_mod)
    importlib.reload(_filters_mod)
    importlib.reload(_agents_mod)

    from agents import (
        DEFAULT_MODELS,
        LLMClient,
        PageSnapshot,
        enrich_lead_contact,
        fetch_page_snapshot,
        fill_missing_reasons,
        run_copy_audit_agent,
        run_discovery_agent,
    )
    from filters import (
        DuplicateTracker,
        FilterRules,
        build_contact_dedup_key,
        build_dedup_key,
        evaluate_exclusions,
        has_known_founder_contact,
        is_valid_official_url,
        verify_email,
    )
    from storage import CRM_STATUSES, LeadStorage

# Load local .env if present (never overrides already-set env vars)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

# ---------------------------------------------------------------------------
# Page config & light styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LeadScout — AI Lead Gen & Copy Audit",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
      div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
      }
      .ls-caption { font-size: 0.85rem; opacity: 0.78; margin-top: -0.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: secrets, formatting, session state
# ---------------------------------------------------------------------------

PROVIDER_SECRET_KEYS: dict[str, tuple[str, ...]] = {
    "Gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "OpenAI": ("OPENAI_API_KEY",),
    "Anthropic": ("ANTHROPIC_API_KEY",),
}


def get_secret(*names: str) -> str:
    """Safely look up a key from Streamlit st.secrets first, then environment/.env."""
    for name in names:
        try:
            if name in st.secrets:
                val = str(st.secrets[name]).strip()
                if val:
                    return val
        except Exception:
            # No secrets.toml locally or running outside Cloud secrets — fall back to env
            pass
        env_val = os.getenv(name, "").strip()
        if env_val:
            return env_val
    return ""


def get_storage() -> LeadStorage:
    if "storage" not in st.session_state:
        st.session_state["storage"] = LeadStorage()
    return st.session_state["storage"]


def fmt_followers(val: int) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.1f}M".rstrip("0").rstrip(".")
    return f"{int(val / 1_000)}k"


def format_contact_display(name: str, role: str) -> str:
    n = (name or "").strip()
    r = (role or "").strip()
    if n.lower().startswith("not found"):
        return n
    if n and r:
        return f"{n} — {r}"
    return n or r or "Not found — founder contact not publicly listed"


def _resolve_founder_social_display(row: dict[str, Any]) -> str:
    fs = str(row.get("founder_social_url") or "").strip()
    if fs and not fs.lower().startswith("not found"):
        return fs

    is_creator = str(row.get("lead_type") or "").strip().lower() == "creator"
    s_url = str(row.get("social_url") or "").strip()
    c_src = str(row.get("contact_source") or "").strip()
    w_url = str(row.get("website_url") or "").strip()
    personal_domains = (
        "linkedin.com/in/", "instagram.com/", "youtube.com/", "youtu.be/",
        "tiktok.com/", "x.com/", "twitter.com/",
    )

    if is_creator:
        if s_url.startswith(("http://", "https://")) and not s_url.lower().startswith("not found"):
            return s_url
        for candidate in (c_src, w_url):
            if candidate.startswith(("http://", "https://")) and any(d in candidate.lower() for d in personal_domains):
                return candidate
    else:
        if c_src.startswith(("http://", "https://")) and any(d in c_src.lower() for d in personal_domains):
            return c_src

    if fs:
        return fs
    c_name = str(row.get("contact_name") or "").strip()
    if not c_name or c_name.lower().startswith("not found"):
        return "Not found — founder contact not publicly listed"
    return "Not found — no personal social profile listed for founder"


def _non_blank(val: Any, fallback: str) -> str:
    s = str(val or "").strip()
    return s if s else fallback


def parse_contact_display(value: str) -> tuple[str, str]:
    text = (value or "").strip()
    if text.lower().startswith("not found"):
        return text, ""
    if "—" in text:
        left, right = text.split("—", 1)
        return left.strip(), right.strip()
    if " - " in text:
        left, right = text.split(" - ", 1)
        return left.strip(), right.strip()
    return text, ""


def _on_provider_change() -> None:
    provider = st.session_state.get("llm_provider", "Gemini")
    st.session_state["model_name"] = DEFAULT_MODELS.get(provider, "gemini-3.5-flash-lite")


def init_session_state() -> None:
    st.session_state.setdefault("llm_provider", "Gemini")
    st.session_state.setdefault("model_name", DEFAULT_MODELS["Gemini"])
    st.session_state.setdefault("last_run_id", "")
    st.session_state.setdefault("last_run_stats", None)
    st.session_state.setdefault("last_run_warnings", [])
    st.session_state.setdefault("last_run_rejections", [])


init_session_state()
storage = get_storage()


# ---------------------------------------------------------------------------
# Sidebar: Settings & API Keys
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings & API Keys")
    st.caption("Sidebar entries always override `st.secrets` and `.env` so any user can plug in their own keys.")

    provider = st.selectbox(
        "LLM Provider",
        options=list(DEFAULT_MODELS.keys()),
        key="llm_provider",
        on_change=_on_provider_change,
    )

    model_name = st.text_input(
        "Model Name",
        key="model_name",
        help=(
            "Editable anytime without changing code. "
            "Suggested defaults — Gemini: gemini-3.5-flash-lite | "
            "OpenAI: gpt-6-luna (or gpt-6.1-terra) | Anthropic: claude-haiku-5-5 (or claude-sonnet-5-6)."
        ),
    )

    env_llm_key = get_secret(*PROVIDER_SECRET_KEYS.get(provider, ()))
    sidebar_llm_key = st.text_input(
        f"{provider} API Key",
        type="password",
        placeholder="Configured via Secrets/.env" if env_llm_key else f"Enter {provider} API key",
        help="Required to run Agent 1 (Discovery) and Agent 2 (Copy Audit).",
    )
    active_llm_key = sidebar_llm_key.strip() or env_llm_key

    st.divider()
    st.subheader("Optional Integrations")

    search_provider = st.selectbox(
        "Search Backend",
        options=["Auto", "DuckDuckGo", "Tavily", "Serper"],
        index=0,
        help="Leave Search API Key blank to use free DuckDuckGo search automatically.",
    )
    env_search_key = get_secret("SEARCH_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY")
    sidebar_search_key = st.text_input(
        "Search API Key (Optional)",
        type="password",
        placeholder="Tavily or Serper (blank = DuckDuckGo)",
        help="Auto-detects Tavily keys starting with 'tvly-', otherwise treats keys as Serper.",
    )
    active_search_key = sidebar_search_key.strip() or env_search_key

    verifier_provider = st.selectbox(
        "Email Verifier Backend",
        options=["Auto", "ZeroBounce", "Hunter"],
        index=0,
        help="When no verifier API key is set, LeadScout runs fast syntax + DNS MX validation in Python.",
    )
    env_verifier_key = get_secret("EMAIL_VERIFIER_API_KEY", "ZEROBOUNCE_API_KEY", "HUNTER_API_KEY")
    sidebar_verifier_key = st.text_input(
        "Email Verifier API Key (Optional)",
        type="password",
        placeholder="ZeroBounce / Hunter (blank = MX check)",
    )
    active_verifier_key = sidebar_verifier_key.strip() or env_verifier_key

    st.divider()
    key_badge = "Loaded" if active_llm_key else "Missing"
    search_badge = (
        "DuckDuckGo (free)"
        if (search_provider == "DuckDuckGo" or not active_search_key)
        else search_provider
    )
    verifier_badge = "DNS MX (local)" if not active_verifier_key else f"{verifier_provider} API"
    st.caption(
        f"**LLM Key:** {key_badge}  \n"
        f"**Search:** {search_badge}  \n"
        f"**Email Check:** {verifier_badge}  \n"
        f"**Storage:** `{storage.backend_name}`"
    )


# ---------------------------------------------------------------------------
# Pipeline execution function
# ---------------------------------------------------------------------------

def _enrich_and_audit_worker(
    cand: dict[str, Any],
    llm: LLMClient,
    niche: str,
    search_api_key: str,
    search_provider: str,
    verifier_api_key: str,
    verifier_provider: str,
) -> tuple[dict[str, Any], Optional[str], Optional[str]]:
    """Thread-safe per-lead enrichment + verification + Agent 2 copy audit worker.

    Returns (lead_dict, rejection_reason_or_none, warning_or_none).
    Never calls Streamlit UI APIs or SQLite directly (safe inside ThreadPoolExecutor).
    """
    name = str(cand.get("name") or "Lead").strip()
    is_creator = str(cand.get("lead_type") or "Startup").strip().lower() == "creator"

    # Dedicated Agent 1 enrichment: domain check + homepage + /contact + /about + linktree/beacons + social + email
    cand, snapshot = enrich_lead_contact(
        cand,
        search_api_key=search_api_key,
        search_provider=search_provider,
        niche=niche,
    )

    # For Creators, never save a row if both Website / Profile URL and Social / Instagram are empty
    if is_creator and not str(cand.get("website_url") or "").strip() and not str(cand.get("social_url") or "").strip():
        return cand, "Creator skipped — both Website / Profile URL and Social / Instagram are empty", None

    # For Startups, skip if brand-domain verification rejected the resolved URL
    if not is_creator and cand.get("_domain_mismatch"):
        return cand, f"Domain mismatch — {cand['_domain_mismatch']}", None

    if snapshot is None:
        raw_url = str(cand.get("website_url") or "").strip()
        snapshot = (
            fetch_page_snapshot(raw_url)
            if raw_url and raw_url.startswith("http")
            else PageSnapshot(url="", ok=False, error="No official URL available")
        )

    # Deterministic email syntax + DNS MX check (or optional verifier API)
    email = str(cand.get("email") or "").strip().lower()
    cand["email"] = email
    cand["email_status"] = verify_email(
        email,
        verifier_api_key=verifier_api_key,
        verifier_provider=verifier_provider,
    )

    # Agent 2 LLM call (reuses already-fetched homepage snapshot)
    warn_msg: Optional[str] = None
    try:
        audit = run_copy_audit_agent(llm=llm, lead=cand, snapshot=snapshot, niche=niche)
        cand["copy_audit_hook"] = audit.copy_audit_hook.strip()
        cand["icebreaker"] = audit.icebreaker.strip()
        cand["_audited"] = True
    except Exception as exc:
        warn_msg = f"Agent 2 skipped audit for {name}: {exc}"
        cand["copy_audit_hook"] = "Audit unavailable — retry later."
        cand["icebreaker"] = (
            f"Saw the latest update on {name} — really interesting momentum in {niche}. "
            f"Quick question on how you're approaching landing page conversion right now?"
        )
        cand["_audited"] = False

    # Guarantee zero blank outreach columns (including Company / Creator Summary)
    cand = fill_missing_reasons(cand, snapshot, niche=niche)
    cand["crm_status"] = "To Contact"
    return cand, None, warn_msg


def execute_lead_pipeline(
    llm: LLMClient,
    niche: str,
    include_startups: bool,
    include_creators: bool,
    min_followers: int,
    max_followers: int,
    rules: FilterRules,
    target_count: int,
    search_api_key: str,
    search_provider: str,
    verifier_api_key: str,
    verifier_provider: str,
) -> None:
    tracker = DuplicateTracker(storage)
    max_rounds = 3 if target_count > 10 else 2
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Split target_count evenly when both Startups and Creators are selected
    if include_startups and include_creators:
        startup_quota = (target_count + 1) // 2
        creator_quota = target_count // 2
    elif include_startups:
        startup_quota = target_count
        creator_quota = 0
    else:
        startup_quota = 0
        creator_quota = target_count

    added_startups = 0
    added_creators = 0

    discovered_total = 0
    duplicates_total = 0
    filtered_total = 0
    approved_total = 0
    audited_total = 0
    new_leads_added: list[dict[str, Any]] = []
    warnings: list[str] = []
    rejections: list[dict[str, str]] = []

    exclude_hints: set[str] = {
        str(r.get("name", "")).strip()
        for r in storage.list_leads(limit=100)
        if r.get("name")
    }

    progress_bar = st.progress(0.0, text="Starting fast concurrent LeadScout pipeline...")
    with st.status("Running LeadScout hybrid pipeline (4 parallel workers)...", expanded=True) as status_box:
        if include_startups and include_creators:
            status_box.write(
                f"Balanced target split: **{startup_quota} Startup(s)** + **{creator_quota} Creator(s)**."
            )

        for round_idx in range(max_rounds):
            rem_startups = max(0, startup_quota - added_startups)
            rem_creators = max(0, creator_quota - added_creators)
            remaining = rem_startups + rem_creators
            if remaining <= 0:
                break

            status_box.write(
                f"**Round {round_idx + 1}/{max_rounds} — Agent 1:** Searching & resolving official domains "
                f"(need {rem_startups} startup(s), {rem_creators} creator(s))..."
            )
            progress_bar.progress(
                min(0.08 + round_idx * 0.14, 0.40),
                text=f"Agent 1 discovering leads (round {round_idx + 1}/{max_rounds})...",
            )

            try:
                raw_candidates, round_warnings = run_discovery_agent(
                    llm=llm,
                    niche=niche,
                    include_startups=rem_startups > 0,
                    include_creators=rem_creators > 0,
                    min_followers=min_followers,
                    max_followers=max_followers,
                    target_batch_size=min(remaining + 8, 25),
                    search_api_key=search_api_key,
                    search_provider=search_provider,
                    round_index=round_idx,
                    exclude_hints=exclude_hints,
                    startup_quota=rem_startups,
                    creator_quota=rem_creators,
                    enrich_contacts=False,  # enrich concurrently after deterministic dedup/exclusion
                    require_known_founder=rules.require_known_founder,
                )
            except Exception as exc:
                warnings.append(str(exc))
                status_box.write(f"Agent 1 stopped: {exc}")
                break

            warnings.extend(round_warnings)
            discovered_total += len(raw_candidates)
            status_box.write(f"Agent 1 returned **{len(raw_candidates)}** raw candidate(s) with verified URLs.")

            if not raw_candidates:
                continue

            # Deterministic Core Logic gate BEFORE concurrent enrichment & Agent 2
            approved_queue: list[dict[str, Any]] = []
            queued_startups = 0
            queued_creators = 0

            for cand in raw_candidates:
                name = str(cand.get("name") or "").strip()
                lead_type = str(cand.get("lead_type") or "Startup").strip()
                is_creator = lead_type.lower() == "creator"
                url = str(cand.get("website_url") or "").strip()

                # Enforce balanced quotas strictly
                if is_creator and (added_creators + queued_creators >= creator_quota):
                    continue
                if not is_creator and (added_startups + queued_startups >= startup_quota):
                    continue

                # Never save news/PR/blocked URLs or startups whose official site couldn't be resolved
                if not is_creator and (not url or not is_valid_official_url(url, lead_type="Startup")):
                    filtered_total += 1
                    rejections.append({
                        "Lead": name,
                        "Stage": "URL Resolution",
                        "Reason": "Could not resolve niche-matching official website (news/PR URL blocked)",
                    })
                    continue

                dedup_key = build_dedup_key(name, lead_type, url)
                cand["dedup_key"] = dedup_key
                cand["niche"] = niche
                cand["run_id"] = run_id

                # 1. Duplicate tracker check (domain/handle + normalized company/creator name + real Contact Name)
                if tracker.is_duplicate(dedup_key):
                    duplicates_total += 1
                    rejections.append({"Lead": name, "Stage": "Duplicate", "Reason": f"Already seen ({dedup_key})"})
                    continue

                if tracker.is_duplicate_name(name):
                    duplicates_total += 1
                    rejections.append({
                        "Lead": name,
                        "Stage": "Duplicate",
                        "Reason": f"Duplicate company/creator name already seen ({name})",
                    })
                    continue

                cand_contact = str(cand.get("contact_name") or "").strip()
                if tracker.is_duplicate_contact(cand_contact):
                    duplicates_total += 1
                    rejections.append({
                        "Lead": name,
                        "Stage": "Duplicate",
                        "Reason": f"Same contact name already seen ({cand_contact})",
                    })
                    continue

                # 2. Team-size, unicorn/giant, generic contact name, optional known-founder, in-house copywriter & follower-range check
                passed, reason = evaluate_exclusions(cand, rules, niche=niche)
                if not passed:
                    filtered_total += 1
                    rejections.append({"Lead": name, "Stage": "Exclusion Filter", "Reason": reason})
                    continue

                tracker.mark_batch_seen(dedup_key, contact_name=cand_contact, name=name)
                exclude_hints.add(name)
                approved_queue.append(cand)
                if is_creator:
                    queued_creators += 1
                else:
                    queued_startups += 1

            approved_total += len(approved_queue)
            status_box.write(
                f"Deterministic filters approved **{len(approved_queue)}** lead(s) "
                f"({queued_startups} startup(s), {queued_creators} creator(s)) — enriching & auditing concurrently..."
            )

            if not approved_queue:
                continue

            # Concurrent per-lead enrichment + email verification + Agent 2 copy audits (4 workers)
            with ThreadPoolExecutor(max_workers=4) as executor:
                future_map = {
                    executor.submit(
                        _enrich_and_audit_worker,
                        cand,
                        llm,
                        niche,
                        search_api_key,
                        search_provider,
                        verifier_api_key,
                        verifier_provider,
                    ): cand
                    for cand in approved_queue
                }
                for fut in as_completed(future_map):
                    orig = future_map[fut]
                    lead_name = str(orig.get("name") or "Lead")
                    try:
                        enriched, reject_reason, warn_msg = fut.result()
                    except Exception as exc:
                        warnings.append(f"Worker error for {lead_name}: {exc}")
                        continue

                    if warn_msg:
                        warnings.append(warn_msg)
                    if reject_reason:
                        filtered_total += 1
                        rejections.append({"Lead": lead_name, "Stage": "Enrichment Guard", "Reason": reject_reason})
                        continue

                    if enriched.pop("_audited", False):
                        audited_total += 1
                    enriched.pop("_domain_mismatch", None)

                    # Re-check known-founder requirement before saving to SQLite
                    enriched_contact = str(enriched.get("contact_name") or "").strip()
                    enriched_role = str(enriched.get("contact_role") or "").strip()
                    if rules.require_known_founder:
                        has_founder, founder_reason = has_known_founder_contact(enriched_contact, enriched_role)
                        if not has_founder:
                            filtered_total += 1
                            rejections.append({"Lead": lead_name, "Stage": "Exclusion Filter", "Reason": founder_reason})
                            continue

                    # Re-check contact-name dedup in case enrichment filled in a real person's name
                    contact_ck = build_contact_dedup_key(enriched_contact)
                    is_creator = str(enriched.get("lead_type") or "Startup").strip().lower() == "creator"
                    orig_contact_ck = build_contact_dedup_key(str(orig.get("contact_name") or ""))
                    if contact_ck and contact_ck != orig_contact_ck and tracker.is_duplicate_contact(enriched_contact):
                        duplicates_total += 1
                        rejections.append({
                            "Lead": lead_name,
                            "Stage": "Duplicate",
                            "Reason": f"Same contact name already saved ({enriched_contact})",
                        })
                        continue

                    inserted = storage.upsert_lead(enriched)
                    if inserted:
                        if contact_ck:
                            storage.mark_seen(contact_ck, entity_type="contact", raw_value=enriched_contact)
                        tracker.mark_batch_seen(
                            str(enriched.get("dedup_key") or ""),
                            contact_name=enriched_contact,
                            name=str(enriched.get("name") or lead_name),
                        )
                        new_leads_added.append(enriched)
                        if is_creator:
                            added_creators += 1
                        else:
                            added_startups += 1
                    else:
                        duplicates_total += 1

                    frac = 0.40 + 0.56 * (len(new_leads_added) / max(target_count, 1))
                    progress_bar.progress(
                        min(frac, 0.98),
                        text=f"Completed {lead_name} ({len(new_leads_added)}/{target_count} saved)...",
                    )

        progress_bar.progress(
            1.0,
            text=f"Done! Added {len(new_leads_added)} lead(s) ({added_startups} startups, {added_creators} creators).",
        )
        status_box.update(
            label=f"Finished — {len(new_leads_added)} new lead(s) ({added_startups} startups, {added_creators} creators)",
            state="complete" if new_leads_added else "error",
            expanded=False,
        )

    storage.log_run(
        niche=niche,
        discovered_count=discovered_total,
        duplicate_count=duplicates_total,
        filtered_count=filtered_total,
        approved_count=approved_total,
        audited_count=audited_total,
    )

    st.session_state["last_run_id"] = run_id
    st.session_state["last_run_stats"] = {
        "niche": niche,
        "discovered": discovered_total,
        "duplicates": duplicates_total,
        "filtered": filtered_total,
        "approved": approved_total,
        "audited": audited_total,
        "added": len(new_leads_added),
        "added_startups": added_startups,
        "added_creators": added_creators,
        "startup_quota": startup_quota,
        "creator_quota": creator_quota,
    }
    st.session_state["last_run_warnings"] = warnings
    st.session_state["last_run_rejections"] = rejections


# ---------------------------------------------------------------------------
# Main Dashboard Header & Inputs
# ---------------------------------------------------------------------------

st.title("🎯 LeadScout")
st.markdown(
    '<p class="ls-caption">AI-powered lead discovery & conversion copy audits — '
    'deterministic filtering runs first so tokens are never wasted on duplicates or poor fits.</p>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    top_col1, top_col2, top_col3 = st.columns([2.2, 1.5, 1.0])
    with top_col1:
        niche = st.text_input(
            "Niche / Industry",
            value="Health & Wellness",
            placeholder="e.g., Health & Wellness, B2B SaaS, Specialty Coffee",
        )
    with top_col2:
        st.write("**Target Types**")
        chk1, chk2 = st.columns(2)
        with chk1:
            include_startups = st.checkbox("Recently Funded / Growing Startups", value=True)
        with chk2:
            include_creators = st.checkbox("Mid-Tier Creators", value=True)
    with top_col3:
        target_count = st.number_input(
            "Leads to Find",
            min_value=1,
            max_value=50,
            value=15,
            step=1,
        )
        if include_startups and include_creators:
            _sq = (int(target_count) + 1) // 2
            _cq = int(target_count) // 2
            st.caption(f"Balanced split: **{_sq} Startups / {_cq} Creators**")

    mid_col1, mid_col2 = st.columns([1.4, 2.0])
    with mid_col1:
        follower_range = st.slider(
            "Creator Follower Range",
            min_value=10_000,
            max_value=2_000_000,
            value=(100_000, 800_000),
            step=10_000,
            disabled=not include_creators,
            help="Mid-tier creator audience target (default: 100k to 800k).",
        )
        st.caption(f"Selected range: **{fmt_followers(follower_range[0])}** to **{fmt_followers(follower_range[1])}** followers")

    with mid_col2:
        st.write("**Exclusion Rules (Deterministic Python — 0 LLM tokens)**")
        ex_c1, ex_c2, ex_c3 = st.columns([1.2, 1.1, 1.5])
        with ex_c1:
            exclude_unicorns = st.checkbox("Exclude unicorns / enterprises", value=True)
        with ex_c2:
            max_team_size = st.number_input(
                "Max team size",
                min_value=5,
                max_value=1000,
                value=50,
                step=5,
            )
        with ex_c3:
            exclude_inhouse_copywriters = st.checkbox(
                "Exclude in-house copywriters / large marketing teams",
                value=True,
            )
        require_known_founder = st.checkbox(
            "Only include leads with a known Founder / Contact Name",
            value=False,
            help="When checked, skips leads whose Founder / Contact Name is empty, Unknown, Founder, or Not found.",
        )

    btn_col, hint_col = st.columns([1.2, 3.0])
    with btn_col:
        find_clicked = st.button("🚀 Find Leads", type="primary", width="stretch")
    with hint_col:
        if not active_llm_key:
            st.warning(f"Add your **{provider} API Key** in the sidebar (or in Secrets / `.env`) to run discovery.")

if find_clicked:
    if not active_llm_key:
        st.error(f"Missing {provider} API Key. Enter it in the sidebar or configure Secrets / `.env`.")
    elif not niche.strip():
        st.error("Please enter a Niche / Industry.")
    elif not (include_startups or include_creators):
        st.error("Select at least one Target Type (Startups or Mid-Tier Creators).")
    else:
        try:
            llm_client = LLMClient(provider=provider, api_key=active_llm_key, model=model_name)
            rules = FilterRules(
                exclude_unicorns=exclude_unicorns,
                max_team_size=int(max_team_size),
                exclude_inhouse_copywriters=exclude_inhouse_copywriters,
                min_followers=int(follower_range[0]),
                max_followers=int(follower_range[1]),
                require_known_founder=require_known_founder,
            )
            execute_lead_pipeline(
                llm=llm_client,
                niche=niche.strip(),
                include_startups=include_startups,
                include_creators=include_creators,
                min_followers=int(follower_range[0]),
                max_followers=int(follower_range[1]),
                rules=rules,
                target_count=int(target_count),
                search_api_key=active_search_key,
                search_provider=search_provider,
                verifier_api_key=active_verifier_key,
                verifier_provider=verifier_provider,
            )
        except Exception as exc:
            st.error(str(exc))


# ---------------------------------------------------------------------------
# Last Run Funnel Transparency
# ---------------------------------------------------------------------------

if st.session_state.get("last_run_stats"):
    stats = st.session_state["last_run_stats"]
    split_note = ""
    if "added_startups" in stats and "added_creators" in stats:
        split_note = f" ({stats['added_startups']} startups, {stats['added_creators']} creators)"
    with st.expander(
        f"Last Run Funnel — {stats['niche']}: {stats['discovered']} discovered → "
        f"{stats['duplicates']} dupes skipped → {stats['filtered']} filtered out → "
        f"{stats['added']} added{split_note}",
        expanded=False,
    ):
        fc = st.columns(5)
        fc[0].metric("Discovered", stats["discovered"])
        fc[1].metric("Duplicates Skipped", stats["duplicates"])
        fc[2].metric("Filtered Out", stats["filtered"])
        fc[3].metric("Sent to Agent 2", stats["approved"])
        fc[4].metric("Saved New Leads", stats["added"])

        if st.session_state.get("last_run_warnings"):
            for w in st.session_state["last_run_warnings"][:8]:
                st.warning(w)
        if st.session_state.get("last_run_rejections"):
            st.caption("Filtered / Duplicate Breakdown")
            st.dataframe(
                pd.DataFrame(st.session_state["last_run_rejections"]),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Results & CRM View
# ---------------------------------------------------------------------------

st.divider()
hdr_col, toggle_col, clear_col = st.columns([2.2, 1.7, 1.1])
with hdr_col:
    st.subheader("Leads & Outreach CRM")
with toggle_col:
    view_mode = st.radio(
        "View",
        options=["All Saved Leads", "Latest Run Only"],
        horizontal=True,
        label_visibility="collapsed",
    )
with clear_col:
    with st.popover("🗑️ Clear All Saved Leads", width="stretch"):
        st.warning("This permanently deletes all saved leads and resets the duplicate tracker.")
        confirm_wipe = st.button("Confirm Delete All", type="primary", width="stretch")
        if confirm_wipe:
            deleted = storage.clear_all_leads(forget_seen=True)
            st.session_state["last_run_id"] = ""
            st.session_state["last_run_stats"] = None
            st.session_state["last_run_warnings"] = []
            st.session_state["last_run_rejections"] = []
            st.toast(f"Cleared {deleted} saved lead(s) and reset duplicate tracker.")
            st.rerun()

active_run_id = st.session_state.get("last_run_id") or storage.get_latest_run_id()
if view_mode == "Latest Run Only":
    all_leads = storage.list_leads(limit=1000, run_id=active_run_id) if active_run_id else []
else:
    all_leads = storage.list_leads(limit=1000)

m1, m2, m3, m4, m5 = st.columns(5)
startup_count = sum(1 for r in all_leads if str(r.get("lead_type", "")).lower() == "startup")
creator_count = sum(1 for r in all_leads if str(r.get("lead_type", "")).lower() == "creator")
valid_email_count = sum(1 for r in all_leads if r.get("email_status") in {"Valid", "MX Valid"})
active_crm_count = sum(1 for r in all_leads if r.get("crm_status") in {"Replied", "Follow-Up Needed"})

m1.metric("Leads Shown" if view_mode == "Latest Run Only" else "Total Saved Leads", len(all_leads))
m2.metric("Startups", startup_count)
m3.metric("Creators", creator_count)
m4.metric("Valid / MX Valid Emails", valid_email_count)
m5.metric("Replied / Follow-Up", active_crm_count)

if not all_leads:
    st.info("No leads saved yet. Configure your settings and click **Find Leads** to populate your CRM.")
else:
    # Quick filters
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.8, 1.0, 1.0, 1.0])
    with f_col1:
        search_filter = st.text_input("Filter leads", placeholder="Search company, contact, niche, or hook...")
    with f_col2:
        type_filter = st.selectbox("Type", options=["All", "Startup", "Creator"])
    with f_col3:
        email_filter = st.selectbox(
            "Email Status",
            options=["All", "Valid", "MX Valid", "Risky", "Unverified", "Invalid"],
        )
    with f_col4:
        crm_filter = st.selectbox("CRM Status", options=["All"] + list(CRM_STATUSES))

    filtered_rows = all_leads
    if search_filter.strip():
        q = search_filter.strip().lower()
        filtered_rows = [
            r
            for r in filtered_rows
            if q in " ".join(
                str(r.get(k, ""))
                for k in (
                    "name", "company_summary", "contact_name", "contact_role",
                    "contact_source", "social_url", "founder_social_url", "email", "niche",
                    "copy_audit_hook", "icebreaker",
                )
            ).lower()
        ]
    if type_filter != "All":
        filtered_rows = [r for r in filtered_rows if str(r.get("lead_type", "")).lower() == type_filter.lower()]
    if email_filter != "All":
        filtered_rows = [r for r in filtered_rows if r.get("email_status") == email_filter]
    if crm_filter != "All":
        filtered_rows = [r for r in filtered_rows if r.get("crm_status") == crm_filter]

    display_records = [
        {
            "dedup_key": r["dedup_key"],
            "Name/Company": r.get("name", ""),
            "Type": r.get("lead_type", ""),
            "Company / Creator Summary": _non_blank(
                r.get("company_summary"),
                (
                    f"{r.get('niche') or 'Creator'} profile — follower count not publicly listed."
                    if str(r.get("lead_type", "")).lower() == "creator"
                    else f"{r.get('niche') or 'Startup'} company — headcount not publicly listed."
                ),
            ),
            "Website/Profile URL": _non_blank(r.get("website_url"), "Not found — no official website matched this niche"),
            "Social / Instagram": _non_blank(r.get("social_url"), "Not found — no matching Instagram/social profile in search results"),
            "Contact Name & Role": format_contact_display(r.get("contact_name", ""), r.get("contact_role", "")),
            "Founder Social Media": _resolve_founder_social_display(r),
            "LinkedIn / Contact Source": _non_blank(r.get("contact_source"), "Not found — no LinkedIn or contact page publicly listed"),
            "Email": _non_blank(r.get("email"), "Not found — no public email on site or search"),
            "Email Status": r.get("email_status", "Unverified"),
            "Copy Audit Hook": r.get("copy_audit_hook", ""),
            "2-Sentence Personalized Icebreaker": r.get("icebreaker", ""),
            "CRM Status": r.get("crm_status", "To Contact")
            if r.get("crm_status") in CRM_STATUSES
            else "To Contact",
        }
        for r in filtered_rows
    ]

    df = pd.DataFrame(display_records)

    edited_df = st.data_editor(
        df,
        key="leads_editor",
        hide_index=True,
        width="stretch",
        height=min(max(240, 48 + len(df) * 44), 600),
        column_order=[
            "Name/Company",
            "Type",
            "Company / Creator Summary",
            "Website/Profile URL",
            "Social / Instagram",
            "Contact Name & Role",
            "Founder Social Media",
            "LinkedIn / Contact Source",
            "Email",
            "Email Status",
            "Copy Audit Hook",
            "2-Sentence Personalized Icebreaker",
            "CRM Status",
        ],
        disabled=["Name/Company", "Type", "Website/Profile URL", "Email Status"],
        column_config={
            "dedup_key": None,
            "Name/Company": st.column_config.TextColumn("Name / Company", width="medium"),
            "Type": st.column_config.TextColumn("Type", width="small"),
            "Company / Creator Summary": st.column_config.TextColumn("Company / Creator Summary", width="large"),
            "Website/Profile URL": st.column_config.LinkColumn("Website / Profile URL", width="medium"),
            "Social / Instagram": st.column_config.LinkColumn("Social / Instagram", width="medium"),
            "Contact Name & Role": st.column_config.TextColumn("Contact Name & Role", width="medium"),
            "Founder Social Media": st.column_config.LinkColumn("Founder Social Media", width="medium"),
            "LinkedIn / Contact Source": st.column_config.LinkColumn("LinkedIn / Contact Source", width="medium"),
            "Email": st.column_config.TextColumn("Email", width="medium"),
            "Email Status": st.column_config.TextColumn("Email Status", width="small"),
            "Copy Audit Hook": st.column_config.TextColumn("Copy Audit Hook", width="large"),
            "2-Sentence Personalized Icebreaker": st.column_config.TextColumn(
                "2-Sentence Personalized Icebreaker", width="large"
            ),
            "CRM Status": st.column_config.SelectboxColumn(
                "CRM Status",
                options=list(CRM_STATUSES),
                required=True,
                width="small",
            ),
        },
    )

    # Auto-persist inline edits (summary, CRM status, social, email, contact, source, hook, icebreaker) to SQLite
    changed_count = 0
    for idx in range(len(df)):
        key = str(df.iloc[idx]["dedup_key"])
        updates: dict[str, Any] = {}
        new_crm = str(edited_df.iloc[idx]["CRM Status"])
        if new_crm != str(df.iloc[idx]["CRM Status"]):
            updates["crm_status"] = new_crm

        new_summary = str(edited_df.iloc[idx]["Company / Creator Summary"] or "").strip()
        if new_summary != str(df.iloc[idx]["Company / Creator Summary"] or "").strip():
            updates["company_summary"] = new_summary

        new_social = str(edited_df.iloc[idx]["Social / Instagram"] or "").strip()
        if new_social != str(df.iloc[idx]["Social / Instagram"] or "").strip():
            updates["social_url"] = new_social

        new_founder_social = str(edited_df.iloc[idx]["Founder Social Media"] or "").strip()
        if new_founder_social != str(df.iloc[idx]["Founder Social Media"] or "").strip():
            updates["founder_social_url"] = new_founder_social

        new_source = str(edited_df.iloc[idx]["LinkedIn / Contact Source"] or "").strip()
        if new_source != str(df.iloc[idx]["LinkedIn / Contact Source"] or "").strip():
            updates["contact_source"] = new_source

        new_email = str(edited_df.iloc[idx]["Email"] or "").strip()
        if new_email != str(df.iloc[idx]["Email"] or "").strip():
            updates["email"] = new_email
            updates["email_status"] = verify_email(
                new_email,
                verifier_api_key=active_verifier_key,
                verifier_provider=verifier_provider,
            )

        new_contact = str(edited_df.iloc[idx]["Contact Name & Role"] or "")
        if new_contact != str(df.iloc[idx]["Contact Name & Role"] or ""):
            c_name, c_role = parse_contact_display(new_contact)
            updates["contact_name"] = c_name
            updates["contact_role"] = c_role

        new_hook = str(edited_df.iloc[idx]["Copy Audit Hook"] or "")
        if new_hook != str(df.iloc[idx]["Copy Audit Hook"] or ""):
            updates["copy_audit_hook"] = new_hook

        new_ice = str(edited_df.iloc[idx]["2-Sentence Personalized Icebreaker"] or "")
        if new_ice != str(df.iloc[idx]["2-Sentence Personalized Icebreaker"] or ""):
            updates["icebreaker"] = new_ice

        if updates and storage.update_lead_fields(key, updates):
            changed_count += 1

    if changed_count > 0:
        st.toast(f"Saved {changed_count} lead update(s) to {storage.backend_name}.")
        st.rerun()

    # Export / Save Session row
    export_df = edited_df.drop(columns=["dedup_key"], errors="ignore")
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    session_json_bytes = storage.export_session_json().encode("utf-8")

    exp_c1, exp_c2, exp_c3 = st.columns([1.2, 1.4, 2.0])
    with exp_c1:
        st.download_button(
            "⬇️ Download as CSV",
            data=csv_bytes,
            file_name="leadscout_leads.csv",
            mime="text/csv",
            width="stretch",
        )
    with exp_c2:
        st.download_button(
            "💾 Export Session State (JSON)",
            data=session_json_bytes,
            file_name="leadscout_session.json",
            mime="application/json",
            width="stretch",
        )
    with exp_c3:
        st.caption("All CRM edits save automatically to local SQLite. Export JSON to back up across Streamlit Cloud restarts.")

# Restore session snapshot (useful even when DB starts empty on Cloud)
with st.expander("Import / Restore Session State (JSON)", expanded=False):
    uploaded_session = st.file_uploader(
        "Upload a previously exported `leadscout_session.json` file",
        type=["json"],
        accept_multiple_files=False,
    )
    if uploaded_session is not None and st.button("Restore Uploaded Session"):
        try:
            summary = storage.import_session_json(uploaded_session.getvalue().decode("utf-8"))
            st.success(
                f"Restored {summary['leads_added']} new lead(s) and "
                f"{summary['seen_keys_added']} seen deduplication key(s)."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not restore session JSON: {exc}")
