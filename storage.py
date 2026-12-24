"""SQLite persistence layer for LeadScout (leads, deduplication keys, CRM status, and run logs).

Falls back cleanly to in-memory JSON storage if SQLite is unavailable or unwritable.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "leadscout.db"
CRM_STATUSES = ("To Contact", "Replied", "Follow-Up Needed")

_COMPANY_NAME_SUFFIXES = {
    "inc", "incorporated", "llc", "co", "company", "corp", "corporation",
    "ltd", "limited", "plc", "llp", "lp", "gmbh", "health", "wellness",
}


def normalize_company_name(name: str) -> str:
    """Normalize a company/creator name for strict duplicate detection.

    Lowercases, strips punctuation and spaces, and removes trailing suffixes
    like inc, llc, co, health, wellness, etc.
    """
    raw = (name or "").strip().lower()
    if not raw:
        return ""
    cleaned = raw.replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"\bl\.l\.c\.?\b", "llc", cleaned)
    cleaned = re.sub(r"\bp\.l\.c\.?\b", "plc", cleaned)
    cleaned = re.sub(r"\bl\.p\.?\b", "lp", cleaned)
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    if not tokens:
        return ""
    while len(tokens) > 1 and tokens[-1] in _COMPANY_NAME_SUFFIXES:
        tokens.pop()
    return "".join(tokens)


def build_name_dedup_key(name: str) -> str:
    """Build a deterministic dedup key from a normalized company/creator name."""
    norm = normalize_company_name(name)
    return f"cname:{norm}" if norm else ""


_PERSONAL_SOCIAL_PREFIXES = (
    "linkedin.com/in/",
    "instagram.com/",
    "youtube.com/",
    "youtu.be/",
    "tiktok.com/",
    "x.com/",
    "twitter.com/",
)


def _is_personal_social_or_linkedin(url: str) -> bool:
    u = (url or "").strip()
    low = u.lower()
    if not u.startswith(("http://", "https://")) or low.startswith("not found"):
        return False
    if any(
        bad in low
        for bad in ("/p/", "/reel/", "/reels/", "/stories/", "/explore/", "/tags/", "/tag/", "/share", "linktr.ee", "/intent/")
    ):
        return False
    return any(dom in low for dom in _PERSONAL_SOCIAL_PREFIXES)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LeadStorage:
    """Thread-safe lightweight SQLite store with graceful JSON/memory fallback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._use_fallback = False
        self._fallback_leads: dict[str, dict[str, Any]] = {}
        self._fallback_seen: set[str] = set()
        self._fallback_runs: list[dict[str, Any]] = []
        self._init_db()

    @property
    def backend_name(self) -> str:
        return "in-memory" if self._use_fallback else f"sqlite ({self.db_path.name})"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS leads (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        dedup_key TEXT UNIQUE NOT NULL,
                        name TEXT NOT NULL,
                        lead_type TEXT NOT NULL,
                        company_summary TEXT DEFAULT '',
                        website_url TEXT DEFAULT '',
                        social_url TEXT DEFAULT '',
                        founder_social_url TEXT DEFAULT '',
                        contact_name TEXT DEFAULT '',
                        contact_role TEXT DEFAULT '',
                        contact_source TEXT DEFAULT '',
                        email TEXT DEFAULT '',
                        email_status TEXT DEFAULT 'Unverified',
                        recent_news TEXT DEFAULT '',
                        follower_count INTEGER,
                        team_size_estimate INTEGER,
                        copy_audit_hook TEXT DEFAULT '',
                        icebreaker TEXT DEFAULT '',
                        crm_status TEXT DEFAULT 'To Contact',
                        niche TEXT DEFAULT '',
                        source_query TEXT DEFAULT '',
                        run_id TEXT DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS seen_entities (
                        dedup_key TEXT PRIMARY KEY,
                        entity_type TEXT NOT NULL,
                        raw_value TEXT NOT NULL,
                        first_seen_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS run_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        niche TEXT NOT NULL,
                        discovered_count INTEGER DEFAULT 0,
                        duplicate_count INTEGER DEFAULT 0,
                        filtered_count INTEGER DEFAULT 0,
                        approved_count INTEGER DEFAULT 0,
                        audited_count INTEGER DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                # Lightweight schema migration for existing DBs
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(leads)").fetchall()}
                expected_cols = (
                    ("company_summary", "TEXT DEFAULT ''"),
                    ("website_url", "TEXT DEFAULT ''"),
                    ("social_url", "TEXT DEFAULT ''"),
                    ("founder_social_url", "TEXT DEFAULT ''"),
                    ("contact_name", "TEXT DEFAULT ''"),
                    ("contact_role", "TEXT DEFAULT ''"),
                    ("contact_source", "TEXT DEFAULT ''"),
                    ("email", "TEXT DEFAULT ''"),
                    ("email_status", "TEXT DEFAULT 'Unverified'"),
                    ("recent_news", "TEXT DEFAULT ''"),
                    ("follower_count", "INTEGER"),
                    ("team_size_estimate", "INTEGER"),
                    ("copy_audit_hook", "TEXT DEFAULT ''"),
                    ("icebreaker", "TEXT DEFAULT ''"),
                    ("crm_status", "TEXT DEFAULT 'To Contact'"),
                    ("niche", "TEXT DEFAULT ''"),
                    ("source_query", "TEXT DEFAULT ''"),
                    ("run_id", "TEXT DEFAULT ''"),
                )
                for col_name, col_def in expected_cols:
                    if col_name not in cols:
                        conn.execute(f"ALTER TABLE leads ADD COLUMN {col_name} {col_def}")
                # Backfill normalized company/creator name dedup keys & founder_social_url for existing leads
                now = _utc_now()
                existing_rows = conn.execute(
                    "SELECT id, name, lead_type, website_url, social_url, contact_source, founder_social_url FROM leads"
                ).fetchall()
                for row in existing_rows:
                    nk = build_name_dedup_key(str(row["name"] or ""))
                    if nk:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO seen_entities (dedup_key, entity_type, raw_value, first_seen_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (nk, "cname", str(row["name"] or ""), now),
                        )

                    cur_fs = str(row["founder_social_url"] or "").strip()
                    ltype = str(row["lead_type"] or "").strip().lower()
                    s_url = str(row["social_url"] or "").strip()
                    c_src = str(row["contact_source"] or "").strip()
                    w_url = str(row["website_url"] or "").strip()

                    # If a Creator currently has LinkedIn or Not found while an Instagram URL exists, prefer Instagram
                    creator_has_ig = ltype == "creator" and "instagram.com/" in s_url.lower() and _is_personal_social_or_linkedin(s_url)
                    if not cur_fs or cur_fs.lower().startswith("not found") or (
                        creator_has_ig and "instagram.com/" not in cur_fs.lower()
                    ):
                        backfill_fs = ""
                        if ltype == "creator":
                            if s_url.startswith(("http://", "https://")) and not s_url.lower().startswith("not found") and _is_personal_social_or_linkedin(s_url):
                                backfill_fs = s_url
                            elif _is_personal_social_or_linkedin(c_src):
                                backfill_fs = c_src
                            elif _is_personal_social_or_linkedin(w_url):
                                backfill_fs = w_url
                        elif _is_personal_social_or_linkedin(c_src):
                            backfill_fs = c_src
                        if backfill_fs:
                            conn.execute(
                                "UPDATE leads SET founder_social_url = ?, updated_at = ? WHERE id = ?",
                                (backfill_fs, now, row["id"]),
                            )
        except (sqlite3.Error, OSError):
            self._use_fallback = True

    def is_seen(self, dedup_key: str) -> bool:
        if not dedup_key:
            return False
        if self._use_fallback:
            return dedup_key in self._fallback_seen or dedup_key in self._fallback_leads
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT 1 FROM seen_entities WHERE dedup_key = ? UNION SELECT 1 FROM leads WHERE dedup_key = ? LIMIT 1",
                    (dedup_key, dedup_key),
                ).fetchone()
                return row is not None
        except sqlite3.Error:
            return dedup_key in self._fallback_seen

    def is_name_seen(self, name: str) -> bool:
        """Return True if a lead with the same normalized company/creator name was already seen."""
        name_key = build_name_dedup_key(name)
        if not name_key:
            return False
        if self.is_seen(name_key):
            return True
        if self._use_fallback:
            return any(
                build_name_dedup_key(str(r.get("name") or "")) == name_key
                for r in self._fallback_leads.values()
            )
        try:
            with self._connect() as conn:
                rows = conn.execute("SELECT name FROM leads").fetchall()
                return any(build_name_dedup_key(str(r["name"] or "")) == name_key for r in rows)
        except sqlite3.Error:
            return False

    def mark_seen(self, dedup_key: str, entity_type: str = "entity", raw_value: str = "") -> None:
        if not dedup_key:
            return
        if self._use_fallback:
            self._fallback_seen.add(dedup_key)
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO seen_entities (dedup_key, entity_type, raw_value, first_seen_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (dedup_key, entity_type, raw_value or dedup_key, _utc_now()),
                )
        except sqlite3.Error:
            self._fallback_seen.add(dedup_key)

    def get_all_seen_keys(self) -> set[str]:
        if self._use_fallback:
            return set(self._fallback_seen) | set(self._fallback_leads.keys())
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT dedup_key FROM seen_entities UNION SELECT dedup_key FROM leads"
                ).fetchall()
                return {str(r["dedup_key"]) for r in rows}
        except sqlite3.Error:
            return set(self._fallback_seen)

    def upsert_lead(self, lead: dict[str, Any]) -> bool:
        """Insert a new lead and register its dedup_key.

        Returns True if newly inserted, False if it already existed.
        """
        dedup_key = str(lead.get("dedup_key") or "").strip()
        if not dedup_key:
            return False

        now = _utc_now()
        crm_status = lead.get("crm_status") or "To Contact"
        if crm_status not in CRM_STATUSES:
            crm_status = "To Contact"

        record = {
            "dedup_key": dedup_key,
            "name": str(lead.get("name") or "Unknown").strip(),
            "lead_type": str(lead.get("lead_type") or "Startup").strip(),
            "company_summary": str(lead.get("company_summary") or "").strip(),
            "website_url": str(lead.get("website_url") or "").strip(),
            "social_url": str(lead.get("social_url") or "").strip(),
            "founder_social_url": str(lead.get("founder_social_url") or "").strip(),
            "contact_name": str(lead.get("contact_name") or "").strip(),
            "contact_role": str(lead.get("contact_role") or "").strip(),
            "contact_source": str(lead.get("contact_source") or "").strip(),
            "email": str(lead.get("email") or "").strip(),
            "email_status": str(lead.get("email_status") or "Unverified").strip(),
            "recent_news": str(lead.get("recent_news") or "").strip(),
            "follower_count": lead.get("follower_count"),
            "team_size_estimate": lead.get("team_size_estimate"),
            "copy_audit_hook": str(lead.get("copy_audit_hook") or "").strip(),
            "icebreaker": str(lead.get("icebreaker") or "").strip(),
            "crm_status": crm_status,
            "niche": str(lead.get("niche") or "").strip(),
            "source_query": str(lead.get("source_query") or "").strip(),
            "run_id": str(lead.get("run_id") or "").strip(),
            "created_at": str(lead.get("created_at") or now),
            "updated_at": now,
        }

        name_key = build_name_dedup_key(record["name"])

        if self._use_fallback:
            existed = dedup_key in self._fallback_leads
            name_existed = bool(
                name_key
                and (
                    name_key in self._fallback_seen
                    or any(
                        build_name_dedup_key(str(r.get("name") or "")) == name_key
                        for r in self._fallback_leads.values()
                    )
                )
            )
            if not existed and not name_existed:
                self._fallback_leads[dedup_key] = record
                self._fallback_seen.add(dedup_key)
                if name_key:
                    self._fallback_seen.add(name_key)
                return True
            return False

        try:
            with self._connect() as conn:
                if name_key:
                    seen_name_row = conn.execute(
                        "SELECT 1 FROM seen_entities WHERE dedup_key = ? LIMIT 1",
                        (name_key,),
                    ).fetchone()
                    if seen_name_row is not None:
                        return False
                    existing_names = conn.execute("SELECT name FROM leads").fetchall()
                    if any(build_name_dedup_key(str(r["name"] or "")) == name_key for r in existing_names):
                        return False

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO leads (
                        dedup_key, name, lead_type, company_summary, website_url, social_url, founder_social_url,
                        contact_name, contact_role, contact_source, email, email_status, recent_news,
                        follower_count, team_size_estimate, copy_audit_hook, icebreaker, crm_status,
                        niche, source_query, run_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["dedup_key"],
                        record["name"],
                        record["lead_type"],
                        record["company_summary"],
                        record["website_url"],
                        record["social_url"],
                        record["founder_social_url"],
                        record["contact_name"],
                        record["contact_role"],
                        record["contact_source"],
                        record["email"],
                        record["email_status"],
                        record["recent_news"],
                        record["follower_count"],
                        record["team_size_estimate"],
                        record["copy_audit_hook"],
                        record["icebreaker"],
                        record["crm_status"],
                        record["niche"],
                        record["source_query"],
                        record["run_id"],
                        record["created_at"],
                        record["updated_at"],
                    ),
                )
                if cur.rowcount > 0:
                    entity_type = dedup_key.split(":", 1)[0] if ":" in dedup_key else "entity"
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO seen_entities (dedup_key, entity_type, raw_value, first_seen_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (dedup_key, entity_type, record["website_url"] or record["name"], now),
                    )
                    if name_key:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO seen_entities (dedup_key, entity_type, raw_value, first_seen_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (name_key, "cname", record["name"], now),
                        )
                return cur.rowcount > 0
        except sqlite3.Error:
            existed = dedup_key in self._fallback_leads
            name_existed = bool(
                name_key
                and (
                    name_key in self._fallback_seen
                    or any(
                        build_name_dedup_key(str(r.get("name") or "")) == name_key
                        for r in self._fallback_leads.values()
                    )
                )
            )
            if existed or name_existed:
                return False
            self._fallback_leads[dedup_key] = record
            self._fallback_seen.add(dedup_key)
            if name_key:
                self._fallback_seen.add(name_key)
            return True

    def update_crm_status(self, dedup_key: str, crm_status: str) -> bool:
        if not dedup_key or crm_status not in CRM_STATUSES:
            return False
        now = _utc_now()
        if self._use_fallback:
            if dedup_key in self._fallback_leads:
                self._fallback_leads[dedup_key]["crm_status"] = crm_status
                self._fallback_leads[dedup_key]["updated_at"] = now
                return True
            return False
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE leads SET crm_status = ?, updated_at = ? WHERE dedup_key = ?",
                    (crm_status, now, dedup_key),
                )
                return cur.rowcount > 0
        except sqlite3.Error:
            return False

    def bulk_update_crm_statuses(self, updates: dict[str, str]) -> int:
        if not updates:
            return 0
        valid_updates = {k: v for k, v in updates.items() if k and v in CRM_STATUSES}
        if not valid_updates:
            return 0
        now = _utc_now()
        if self._use_fallback:
            count = 0
            for k, v in valid_updates.items():
                if k in self._fallback_leads and self._fallback_leads[k]["crm_status"] != v:
                    self._fallback_leads[k]["crm_status"] = v
                    self._fallback_leads[k]["updated_at"] = now
                    count += 1
            return count
        try:
            with self._connect() as conn:
                updated = 0
                for dedup_key, status in valid_updates.items():
                    cur = conn.execute(
                        "UPDATE leads SET crm_status = ?, updated_at = ? WHERE dedup_key = ? AND crm_status != ?",
                        (status, now, dedup_key, status),
                    )
                    updated += cur.rowcount
                return updated
        except sqlite3.Error:
            return 0

    def update_lead_fields(self, dedup_key: str, fields: dict[str, Any]) -> bool:
        """Persist editable CRM/outreach fields for an existing lead."""
        allowed = {
            "company_summary",
            "social_url",
            "founder_social_url",
            "contact_name",
            "contact_role",
            "contact_source",
            "email",
            "email_status",
            "copy_audit_hook",
            "icebreaker",
            "crm_status",
        }
        clean = {k: v for k, v in fields.items() if k in allowed}
        if "crm_status" in clean and clean["crm_status"] not in CRM_STATUSES:
            clean.pop("crm_status")
        if not dedup_key or not clean:
            return False

        now = _utc_now()
        if self._use_fallback:
            if dedup_key not in self._fallback_leads:
                return False
            self._fallback_leads[dedup_key].update(clean)
            self._fallback_leads[dedup_key]["updated_at"] = now
            return True

        assignments = ", ".join(f"{col} = ?" for col in clean)
        values = list(clean.values()) + [now, dedup_key]
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE leads SET {assignments}, updated_at = ? WHERE dedup_key = ?",
                    values,
                )
                return cur.rowcount > 0
        except sqlite3.Error:
            return False

    def get_latest_run_id(self) -> str:
        """Return the most recently saved non-empty run_id."""
        if self._use_fallback:
            rows = sorted(self._fallback_leads.values(), key=lambda r: r.get("created_at", ""), reverse=True)
            for r in rows:
                rid = str(r.get("run_id") or "").strip()
                if rid:
                    return rid
            return ""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT run_id FROM leads WHERE run_id != '' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                return str(row["run_id"]) if row else ""
        except sqlite3.Error:
            return ""

    def list_leads(
        self,
        niche: Optional[str] = None,
        limit: int = 500,
        run_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        if self._use_fallback:
            rows = list(self._fallback_leads.values())
            if run_id:
                rows = [r for r in rows if str(r.get("run_id") or "") == run_id]
            if niche:
                n_lower = niche.strip().lower()
                rows = [r for r in rows if n_lower in str(r.get("niche", "")).lower()]
            rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
            return rows[:limit]
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if run_id:
                clauses.append("run_id = ?")
                params.append(run_id)
            if niche:
                clauses.append("LOWER(niche) LIKE ?")
                params.append(f"%{niche.strip().lower()}%")
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM leads {where_sql} ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def clear_all_leads(self, forget_seen: bool = True) -> int:
        """Delete all saved leads (and optionally reset duplicate tracker & run logs)."""
        if self._use_fallback:
            count = len(self._fallback_leads)
            self._fallback_leads.clear()
            if forget_seen:
                self._fallback_seen.clear()
                self._fallback_runs.clear()
            return count
        try:
            with self._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
                conn.execute("DELETE FROM leads")
                if forget_seen:
                    conn.execute("DELETE FROM seen_entities")
                    conn.execute("DELETE FROM run_logs")
                return int(count)
        except sqlite3.Error:
            return 0

    def delete_lead(self, dedup_key: str, forget_seen: bool = False) -> bool:
        if not dedup_key:
            return False
        if self._use_fallback:
            removed = self._fallback_leads.pop(dedup_key, None)
            existed = removed is not None
            if forget_seen:
                self._fallback_seen.discard(dedup_key)
                if removed:
                    nk = build_name_dedup_key(str(removed.get("name") or ""))
                    if nk:
                        self._fallback_seen.discard(nk)
            return existed
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT name FROM leads WHERE dedup_key = ?", (dedup_key,)).fetchone()
                cur = conn.execute("DELETE FROM leads WHERE dedup_key = ?", (dedup_key,))
                if forget_seen:
                    conn.execute("DELETE FROM seen_entities WHERE dedup_key = ?", (dedup_key,))
                    if row:
                        nk = build_name_dedup_key(str(row["name"] or ""))
                        if nk:
                            conn.execute("DELETE FROM seen_entities WHERE dedup_key = ?", (nk,))
                return cur.rowcount > 0
        except sqlite3.Error:
            return False

    def log_run(
        self,
        niche: str,
        discovered_count: int,
        duplicate_count: int,
        filtered_count: int,
        approved_count: int,
        audited_count: int,
    ) -> None:
        entry = {
            "niche": niche,
            "discovered_count": discovered_count,
            "duplicate_count": duplicate_count,
            "filtered_count": filtered_count,
            "approved_count": approved_count,
            "audited_count": audited_count,
            "created_at": _utc_now(),
        }
        if self._use_fallback:
            self._fallback_runs.insert(0, entry)
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO run_logs (
                        niche, discovered_count, duplicate_count,
                        filtered_count, approved_count, audited_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry["niche"],
                        entry["discovered_count"],
                        entry["duplicate_count"],
                        entry["filtered_count"],
                        entry["approved_count"],
                        entry["audited_count"],
                        entry["created_at"],
                    ),
                )
        except sqlite3.Error:
            self._fallback_runs.insert(0, entry)

    def get_recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        if self._use_fallback:
            return self._fallback_runs[:limit]
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM run_logs ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def export_session_json(self) -> str:
        payload = {
            "version": 1,
            "exported_at": _utc_now(),
            "seen_keys": sorted(self.get_all_seen_keys()),
            "leads": self.list_leads(limit=2000),
            "run_logs": self.get_recent_runs(limit=50),
        }
        return json.dumps(payload, indent=2)

    def import_session_json(self, raw_json: str) -> dict[str, int]:
        """Restore leads & seen keys from an exported LeadScout JSON snapshot."""
        data = json.loads(raw_json)
        imported_leads = 0
        imported_keys = 0

        for lead in data.get("leads", []):
            if isinstance(lead, dict) and lead.get("dedup_key"):
                if self.upsert_lead(lead):
                    imported_leads += 1
                elif lead.get("crm_status"):
                    self.update_crm_status(str(lead["dedup_key"]), str(lead["crm_status"]))

        for key in data.get("seen_keys", []):
            if isinstance(key, str) and key.strip():
                if not self.is_seen(key.strip()):
                    entity_type = key.split(":", 1)[0] if ":" in key else "entity"
                    self.mark_seen(key.strip(), entity_type=entity_type, raw_value=key.strip())
                    imported_keys += 1

        return {"leads_added": imported_leads, "seen_keys_added": imported_keys}
