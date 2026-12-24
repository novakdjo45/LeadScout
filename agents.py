"""Hybrid 2-agent AI pipeline for LeadScout.

- Agent 1 (Discovery & Enrichment Agent): Runs targeted web searches (Tavily / Serper / DDGS)
  and extracts structured candidate leads with public news, founder/marketing contacts,
  and raw team-size / marketing signals for deterministic filtering.
- Agent 2 (Copy Audit & Icebreaker Agent): Runs ONLY on approved, non-duplicate leads.
  Fetches the lead's landing page / bio with requests + BeautifulSoup and generates a
  specific copy_audit_hook and a natural 2-sentence personalized icebreaker.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Type, TypeVar
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from filters import (
    extract_all_public_emails,
    extract_public_email,
    has_known_founder_contact,
    is_blocked_domain,
    is_blocked_outreach_email,
    is_page_relevant_to_niche,
    is_valid_official_url,
    normalize_domain,
)

DEFAULT_HTTP_TIMEOUT = (3, 6)  # (connect_timeout, read_timeout) — strict 6s cap per request

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODELS: dict[str, str] = {
    "Gemini": "gemini-3.5-flash-lite",
    "OpenAI": "gpt-6-luna",
    "Anthropic": "claude-haiku-5-5",
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Pydantic schemas for structured JSON output
# ---------------------------------------------------------------------------

class RawLeadCandidate(BaseModel):
    name: str = Field(description="Company/brand name or creator name/channel.")
    lead_type: Literal["Startup", "Creator"] = Field(description="Either 'Startup' or 'Creator'.")
    website_url: str = Field(
        default="",
        description="Primary official website URL for startups or profile URL for creators.",
    )
    contact_name: str = Field(
        default="",
        description="Founder/CEO/Co-Founder name if publicly known; fallback to Marketing Lead or creator name.",
    )
    contact_role: str = Field(
        default="",
        description="Role of the contact (e.g., Founder, Co-Founder & CEO, Head of Marketing, Creator).",
    )
    contact_source: str = Field(
        default="",
        description="Founder LinkedIn URL or official contact page URL if explicitly shown in snippets.",
    )
    social_url: str = Field(
        default="",
        description="Primary company/brand Instagram, YouTube, TikTok, or X/Twitter profile URL if explicitly shown.",
    )
    founder_social_url: str = Field(
        default="",
        description="Founder/contact person's personal social media profile URL (Instagram, X/Twitter, YouTube, or LinkedIn) if explicitly shown.",
    )
    email: str = Field(
        default="",
        description="ONLY an email explicitly appearing in the search snippets. Leave empty string if not shown.",
    )
    recent_news: str = Field(
        default="",
        description="Concrete recent funding round, product launch, growth milestone, or viral post/content.",
    )
    follower_count: Optional[int] = Field(
        default=None,
        description="Estimated integer follower/subscriber count for creators if mentioned in snippets.",
    )
    team_size_estimate: Optional[int] = Field(
        default=None,
        description="Estimated integer employee/headcount if mentioned in snippets.",
    )
    raw_signals: str = Field(
        default="",
        description="Short verbatim signals from snippets about funding stage, headcount, valuation, or marketing/copy team.",
    )
    company_summary: str = Field(
        default="",
        description=(
            "Concise 1-2 sentence snapshot from open-source snippets. "
            "Startups: what they sell/do, estimated employee count/team size (or 'headcount not publicly listed'), "
            "latest funding round/growth stage, and HQ/region. "
            "Creators: core niche, approximate follower/subscriber count, primary platform, and recent milestone."
        ),
    )
    source_query: str = Field(
        default="",
        description="The search query that surfaced this candidate.",
    )


class DiscoveryBatch(BaseModel):
    leads: list[RawLeadCandidate] = Field(default_factory=list)


class CopyAuditResult(BaseModel):
    copy_audit_hook: str = Field(
        description=(
            "One specific, actionable copywriting weak spot grounded in the fetched page or bio "
            "(e.g., vague hero headline, missing email capture, unclear CTA, feature-heavy positioning)."
        )
    )
    icebreaker: str = Field(
        description=(
            "A natural, non-salesy 2-sentence cold email/DM opener that references their recent news, "
            "funding, or content AND lightly hints at the copy audit angle."
        )
    )


# ---------------------------------------------------------------------------
# JSON parsing helper
# ---------------------------------------------------------------------------

def _extract_json_text(raw: str) -> str:
    """Strip markdown fences or surrounding prose to recover a valid JSON object string."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1]
    return text


def _format_provider_error(provider: str, model: str, exc: Exception) -> RuntimeError:
    msg = str(exc)
    low = msg.lower()
    if "api key" in low or "unauthorized" in low or "401" in low or "authentication" in low:
        return RuntimeError(
            f"{provider} authentication failed. Double-check your API key in the sidebar. ({msg})"
        )
    if "not found" in low or "404" in low or "model" in low and "invalid" in low:
        return RuntimeError(
            f"{provider} model '{model}' was not found or is unavailable. "
            f"Update the Model Name field in the sidebar. ({msg})"
        )
    if "rate limit" in low or "429" in low or "quota" in low:
        return RuntimeError(f"{provider} rate limit or quota exceeded. Please retry shortly. ({msg})")
    return RuntimeError(f"{provider} request failed: {msg}")


# ---------------------------------------------------------------------------
# Multi-provider LLM wrapper (Gemini / OpenAI / Anthropic)
# ---------------------------------------------------------------------------

class LLMClient:
    """Lightweight unified client returning validated Pydantic objects from Gemini, OpenAI, or Anthropic."""

    def __init__(self, provider: str, api_key: str, model: str) -> None:
        self.provider = (provider or "Gemini").strip()
        self.api_key = (api_key or "").strip()
        self.model = (model or DEFAULT_MODELS.get(self.provider, "gemini-3.5-flash-lite")).strip()
        if not self.api_key:
            raise ValueError(f"Please enter your {self.provider} API key in the sidebar (or set it in Secrets / .env).")

    def generate_json(self, system_prompt: str, user_prompt: str, schema: Type[T]) -> T:
        if self.provider == "Gemini":
            return self._call_gemini(system_prompt, user_prompt, schema)
        if self.provider == "OpenAI":
            return self._call_openai(system_prompt, user_prompt, schema)
        if self.provider == "Anthropic":
            return self._call_anthropic(system_prompt, user_prompt, schema)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(self, system_prompt: str, user_prompt: str, schema: Type[T]) -> T:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Missing package 'google-genai'. Run: pip install google-genai") from exc

        try:
            client = genai.Client(api_key=self.api_key)
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=schema,
            )
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            raw_text = getattr(response, "text", "") or ""
            return schema.model_validate(json.loads(_extract_json_text(raw_text)))
        except Exception as exc:
            # Retry once with unconstrained JSON mode if model rejects complex response_schema
            if "schema" in str(exc).lower():
                try:
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=self.api_key)
                    schema_hint = json.dumps(schema.model_json_schema(), indent=2)
                    response = client.models.generate_content(
                        model=self.model,
                        contents=f"{user_prompt}\n\nReturn ONLY valid JSON matching this schema:\n{schema_hint}",
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                        ),
                    )
                    return schema.model_validate(json.loads(_extract_json_text(response.text or "")))
                except Exception as retry_exc:
                    raise _format_provider_error("Gemini", self.model, retry_exc) from retry_exc
            raise _format_provider_error("Gemini", self.model, exc) from exc

    def _call_openai(self, system_prompt: str, user_prompt: str, schema: Type[T]) -> T:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Missing package 'openai'. Run: pip install openai") from exc

        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        full_user = f"{user_prompt}\n\nReturn ONLY a valid JSON object matching this schema:\n{schema_hint}"

        try:
            client = OpenAI(api_key=self.api_key, timeout=45.0)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_user},
            ]
            # Avoid sampling params like temperature so reasoning/newer mini tiers work cleanly.
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
            except Exception as rf_exc:
                if "response_format" in str(rf_exc).lower():
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                    )
                else:
                    raise
            raw_text = response.choices[0].message.content or ""
            return schema.model_validate(json.loads(_extract_json_text(raw_text)))
        except Exception as exc:
            raise _format_provider_error("OpenAI", self.model, exc) from exc

    def _call_anthropic(self, system_prompt: str, user_prompt: str, schema: Type[T]) -> T:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Missing package 'anthropic'. Run: pip install anthropic") from exc

        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        full_user = (
            f"{user_prompt}\n\n"
            f"Respond ONLY with a single raw JSON object (no markdown, no explanation) matching this schema:\n"
            f"{schema_hint}"
        )

        try:
            client = Anthropic(api_key=self.api_key, timeout=45.0)
            # Note: anthropic>=2.0.0 removed temperature/top_p/top_k on Messages API.
            response = client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": full_user}],
            )
            chunks = []
            for block in response.content:
                text_val = getattr(block, "text", None)
                if text_val:
                    chunks.append(text_val)
            raw_text = "\n".join(chunks)
            return schema.model_validate(json.loads(_extract_json_text(raw_text)))
        except Exception as exc:
            raise _format_provider_error("Anthropic", self.model, exc) from exc


# ---------------------------------------------------------------------------
# Web search backends (Tavily / Serper / DuckDuckGo fallback)
# ---------------------------------------------------------------------------

def _search_tavily(query: str, api_key: str, max_results: int = 8) -> list[dict[str, str]]:
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
        },
        timeout=6,
    )
    resp.raise_for_status()
    items = resp.json().get("results", []) or []
    return [
        {
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": str(it.get("content") or "").strip(),
            "query": query,
        }
        for it in items
        if it.get("url")
    ]


def _search_serper(query: str, api_key: str, max_results: int = 8) -> list[dict[str, str]]:
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": max_results},
        timeout=6,
    )
    resp.raise_for_status()
    items = resp.json().get("organic", []) or []
    return [
        {
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("link") or "").strip(),
            "snippet": str(it.get("snippet") or "").strip(),
            "query": query,
        }
        for it in items
        if it.get("link")
    ]


def _search_duckduckgo(query: str, max_results: int = 8) -> list[dict[str, str]]:
    DDGS = None
    try:
        from ddgs import DDGS as _DDGS  # modern renamed package
        DDGS = _DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS as _DDGS  # legacy fallback
            DDGS = _DDGS
        except ImportError as exc:
            raise RuntimeError("Missing package 'ddgs'. Run: pip install ddgs") from exc

    last_err: Optional[Exception] = None
    # ddgs>=9 supports multi-engine routing via `backend`; rotate quickly if one returns empty.
    backends = ("auto", "brave", "bing")
    for backend in backends:
        try:
            with DDGS(timeout=6) as ddgs:
                try:
                    raw_results = list(ddgs.text(query, max_results=max_results, backend=backend) or [])
                except TypeError:
                    # Legacy duckduckgo_search compatibility (no backend argument)
                    raw_results = list(ddgs.text(query, max_results=max_results) or [])
            if raw_results:
                return [
                    {
                        "title": str(it.get("title") or "").strip(),
                        "url": str(it.get("href") or it.get("url") or "").strip(),
                        "snippet": str(it.get("body") or it.get("snippet") or "").strip(),
                        "query": query,
                    }
                    for it in raw_results
                    if it.get("href") or it.get("url")
                ]
        except Exception as exc:
            last_err = exc
            time.sleep(0.15)
    raise RuntimeError(f"DuckDuckGo search failed for '{query}': {last_err or 'No results found.'}")


def search_web_results(
    query: str,
    search_api_key: str = "",
    search_provider: str = "Auto",
    max_results: int = 8,
) -> tuple[list[dict[str, str]], Optional[str]]:
    """Run a single web search using Tavily, Serper, or DuckDuckGo fallback.

    Returns (results, error_message_or_none). Never crashes the pipeline.
    """
    key = (search_api_key or "").strip()
    choice = (search_provider or "Auto").strip().lower()

    try:
        if choice == "tavily" or (choice == "auto" and key.startswith("tvly-")):
            if key:
                return _search_tavily(query, key, max_results=max_results), None
        if choice == "serper" or (choice == "auto" and key and not key.startswith("tvly-")):
            if key:
                return _search_serper(query, key, max_results=max_results), None
        return _search_duckduckgo(query, max_results=max_results), None
    except Exception as exc:
        # If keyed search failed and Auto is selected, fall back gracefully to DuckDuckGo
        if key and choice == "auto":
            try:
                return _search_duckduckgo(query, max_results=max_results), f"API search failed, fell back to DuckDuckGo: {exc}"
            except Exception as ddg_exc:
                return [], f"Search failed: {exc} | Fallback failed: {ddg_exc}"
        return [], str(exc)


# ---------------------------------------------------------------------------
# Safe web page fetcher & copy structure extractor
# ---------------------------------------------------------------------------

@dataclass
class PageSnapshot:
    url: str
    ok: bool
    title: str = ""
    meta_description: str = ""
    h1_list: list[str] = field(default_factory=list)
    cta_labels: list[str] = field(default_factory=list)
    has_email_form: bool = False
    body_text: str = ""
    public_email: str = ""
    public_emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    social_urls: list[str] = field(default_factory=list)
    bio_link_urls: list[str] = field(default_factory=list)
    error: str = ""

    def to_prompt_summary(self) -> str:
        if not self.ok:
            return f"PAGE FETCH UNAVAILABLE ({self.error}). Rely cautiously on the lead's recent news/snippet."
        h1_str = " | ".join(self.h1_list[:3]) if self.h1_list else "(none detected)"
        cta_str = ", ".join(self.cta_labels[:8]) if self.cta_labels else "(none clearly detected)"
        return (
            f"URL: {self.url}\n"
            f"Title: {self.title or '(missing)'}\n"
            f"Meta Description: {self.meta_description or '(missing)'}\n"
            f"H1 Headlines: {h1_str}\n"
            f"Email Capture Form Detected: {'Yes' if self.has_email_form else 'No'}\n"
            f"CTA / Button Labels: {cta_str}\n"
            f"Page Copy Excerpt:\n{self.body_text[:3200]}"
        )


def fetch_page_snapshot(url: str, timeout: tuple[int, int] = DEFAULT_HTTP_TIMEOUT, max_bytes: int = 1_000_000) -> PageSnapshot:
    """Safely download and parse visible landing page text & copywriting cues."""
    clean_url = (url or "").strip()
    if not clean_url:
        return PageSnapshot(url="", ok=False, error="No URL provided")
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    try:
        with requests.get(
            clean_url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        ) as resp:
            if resp.status_code >= 400:
                return PageSnapshot(url=clean_url, ok=False, error=f"HTTP {resp.status_code}")

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "html" not in content_type and "text" not in content_type:
                return PageSnapshot(url=clean_url, ok=False, error=f"Non-HTML content ({content_type or 'unknown'})")

            raw_chunks: list[bytes] = []
            downloaded = 0
            for chunk in resp.iter_content(chunk_size=16_384):
                if not chunk:
                    continue
                raw_chunks.append(chunk)
                downloaded += len(chunk)
                if downloaded >= max_bytes:
                    break
            html = b"".join(raw_chunks).decode(resp.encoding or "utf-8", errors="replace")
    except requests.Timeout:
        return PageSnapshot(url=clean_url, ok=False, error="Request timed out")
    except requests.RequestException as exc:
        return PageSnapshot(url=clean_url, ok=False, error=f"Network error: {exc.__class__.__name__}")
    except Exception as exc:
        return PageSnapshot(url=clean_url, ok=False, error=str(exc))

    try:
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
        if not meta_tag:
            meta_tag = soup.find("meta", attrs={"property": re.compile(r"^og:description$", re.I)})
        if meta_tag and meta_tag.get("content"):
            meta_desc = str(meta_tag["content"]).strip()

        h1_list = [h.get_text(" ", strip=True) for h in soup.find_all("h1") if h.get_text(strip=True)]

        # Check email capture forms BEFORE stripping forms/inputs
        has_email_form = False
        for inp in soup.find_all("input"):
            inp_type = str(inp.get("type") or "").lower()
            placeholder = str(inp.get("placeholder") or "").lower()
            name_attr = str(inp.get("name") or "").lower()
            if inp_type == "email" or "email" in placeholder or "newsletter" in placeholder or "email" in name_attr:
                has_email_form = True
                break

        cta_labels: list[str] = []
        seen_ctas: set[str] = set()
        for el in soup.find_all(["button", "a"]):
            label = " ".join(el.get_text(" ", strip=True).split())
            if 2 <= len(label) <= 45:
                low_label = label.lower()
                if el.name == "button" or any(
                    kw in low_label
                    for kw in (
                        "get started", "book", "join", "subscribe", "shop", "buy", "try",
                        "free", "claim", "download", "sign up", "waitlist", "start", "learn more",
                    )
                ):
                    if low_label not in seen_ctas:
                        seen_ctas.add(low_label)
                        cta_labels.append(label)

        # Find mailto links, LinkedIn, social media (IG/YT/TikTok/X), and bio-link pages before stripping boilerplate
        mailto_emails: list[str] = []
        linkedin_urls: list[str] = []
        social_urls: list[str] = []
        bio_link_urls: list[str] = []
        for a in soup.find_all("a", href=True):
            href = str(a["href"]).strip()
            low_href = href.lower()
            if low_href.startswith("mailto:"):
                raw_em = href[7:].split("?", 1)[0].strip().lower()
                if raw_em:
                    mailto_emails.append(raw_em)
            elif "linkedin.com/in/" in low_href or "linkedin.com/company/" in low_href:
                clean_li = href.split("?", 1)[0].rstrip("/")
                if clean_li.startswith("http") and clean_li not in linkedin_urls:
                    linkedin_urls.append(clean_li)
            elif any(s in low_href for s in ("instagram.com/", "youtube.com/", "tiktok.com/", "x.com/", "twitter.com/")):
                clean_soc = href.split("?", 1)[0].rstrip("/")
                if clean_soc.startswith("http") and clean_soc not in social_urls:
                    social_urls.append(clean_soc)
            elif any(b in low_href for b in ("linktr.ee/", "beacons.ai/", "stan.store/")):
                clean_bio = href.split("?", 1)[0].rstrip("/")
                if clean_bio.startswith("http") and clean_bio not in bio_link_urls:
                    bio_link_urls.append(clean_bio)

        for noisy in soup(["script", "style", "noscript", "svg", "iframe"]):
            noisy.decompose()

        raw_text = soup.get_text(separator=" ", strip=True)
        compact_text = re.sub(r"\s+", " ", raw_text).strip()

        preferred_domain = normalize_domain(clean_url)
        combined_email_source = " ".join(mailto_emails) + " " + compact_text
        found_emails = extract_all_public_emails(combined_email_source, preferred_domain=preferred_domain)
        found_email = found_emails[0] if found_emails else ""

        return PageSnapshot(
            url=clean_url,
            ok=True,
            title=title[:220],
            meta_description=meta_desc[:400],
            h1_list=[h[:200] for h in h1_list[:4]],
            cta_labels=cta_labels[:10],
            has_email_form=has_email_form,
            body_text=compact_text[:4000],
            public_email=found_email,
            public_emails=found_emails,
            linkedin_urls=linkedin_urls[:5],
            social_urls=social_urls[:10],
            bio_link_urls=bio_link_urls[:3],
        )
    except Exception as exc:
        return PageSnapshot(url=clean_url, ok=False, error=f"HTML parse error: {exc}")


# ---------------------------------------------------------------------------
# Search query builder for Agent 1
# ---------------------------------------------------------------------------

def _fmt_followers_short(n: int) -> str:
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{val:.1f}M".rstrip("0").rstrip(".")
    if n >= 1_000:
        return f"{int(round(n / 1_000))}k"
    return str(n)


def build_discovery_queries(
    niche: str,
    include_startups: bool,
    include_creators: bool,
    min_followers: int,
    max_followers: int,
    round_index: int = 0,
) -> list[str]:
    """Generate varied, focused search queries per round to discover fresh leads."""
    queries: list[str] = []
    f_min = _fmt_followers_short(min_followers)
    f_max = _fmt_followers_short(max_followers)

    if include_startups:
        startup_sets = [
            [
                f"{niche} startup raised seed funding 2026 founder",
                f"{niche} startup series A funding news",
                f"growing {niche} startups under 50 employees founder contact",
            ],
            [
                f"{niche} startup pre-seed round announcement",
                f"new {niche} startup brand founder co-founder launch",
                f"emerging {niche} DTC startups funding 2025 2026",
            ],
            [
                f"{niche} startup launch Product Hunt Y Combinator TechCrunch",
                f"seed funded {niche} company marketing lead founder",
            ],
        ]
        queries.extend(startup_sets[round_index % len(startup_sets)])

    if include_creators:
        creator_sets = [
            [
                f"{niche} YouTube creators {f_min} to {f_max} subscribers",
                f"{niche} Instagram influencers {f_min} followers brand collaborations",
                f"{niche} Substack newsletter creators contact email",
            ],
            [
                f"rising {niche} content creators podcast newsletter 2026",
                f"{niche} TikTok creators business inquiries email",
                f"mid-tier {niche} influencers to watch 2026",
            ],
            [
                f"{niche} newsletter writer {f_min} subscribers",
                f"best {niche} Instagram creators under 1M followers",
            ],
        ]
        queries.extend(creator_sets[round_index % len(creator_sets)])

    return queries


# ---------------------------------------------------------------------------
# Official website resolver & contact/email enrichment (Agent 1 helpers)
# ---------------------------------------------------------------------------

_NAME_STOPWORDS = {
    "the", "inc", "llc", "ltd", "co", "corp", "company", "group",
    "official", "website", "site", "startup", "brand", "app", "hq",
}

_ARTICLE_PATH_TOKENS = (
    "/news/", "/article/", "/articles/", "/blog/", "/press/", "/stories/",
    "/post/", "/posts/", "/2024/", "/2025/", "/2026/", "/funding/",
    "/directory/", "/profile/", "/company/", "/companies/",
)

_ENRICHMENT_PATHS = ("/contact", "/contact-us", "/about")


def _root_origin(url: str) -> str:
    candidate = (url or "").strip()
    if not candidate:
        return ""
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    try:
        parsed = urlparse(candidate)
        if not parsed.netloc:
            return ""
        scheme = parsed.scheme if parsed.scheme in {"http", "https"} else "https"
        return f"{scheme}://{parsed.netloc}"
    except Exception:
        return ""


def _company_tokens(company_name: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (company_name or "").lower())
    meaningful = [w for w in words if len(w) >= 2 and w not in _NAME_STOPWORDS]
    return meaningful or words


def resolve_official_website(
    company_name: str,
    niche: str = "",
    recent_news: str = "",
    search_api_key: str = "",
    search_provider: str = "Auto",
) -> str:
    """Resolve a startup's real official root website URL using targeted web search.

    Strictly rejects news, PR, blog, social, and directory domains, AND verifies that
    the winning domain's title/snippet/page text matches the target niche/product
    (preventing name collisions like a protein bar startup matching a musician's site).
    """
    clean_name = (company_name or "").strip()
    if not clean_name:
        return ""

    tokens = _company_tokens(clean_name)
    joined_slug = "".join(tokens)

    queries = []
    if niche.strip():
        queries.append(f'"{clean_name}" {niche.strip()} official website')
    queries.append(f'"{clean_name}" official website')

    scored_candidates: dict[str, tuple[int, str, str]] = {}

    for q in queries:
        rows, _ = search_web_results(
            q,
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=8,
        )
        for row in rows:
            raw_url = row.get("url", "").strip()
            if not raw_url or is_blocked_domain(raw_url, allow_creator_platforms=False):
                continue

            host = normalize_domain(raw_url)
            if not host or "." not in host:
                continue

            host_no_tld = host.split(".", 1)[0]
            host_alnum = re.sub(r"[^a-z0-9]", "", host_no_tld)
            host_full_alnum = re.sub(r"[^a-z0-9]", "", host)
            title_str = row.get("title") or ""
            snippet_str = row.get("snippet") or ""
            title_low = title_str.lower()
            snippet_low = snippet_str.lower()
            path_low = urlparse(raw_url).path.lower()

            # Pre-check obvious snippet industry mismatch (e.g., musician/discography/tour)
            snippet_ok, _ = is_page_relevant_to_niche(
                title_str,
                snippet_str,
                niche=niche,
                recent_news=recent_news,
                lead_name=clean_name,
            )
            if not snippet_ok:
                continue

            score = 0
            if joined_slug and host_alnum == joined_slug:
                score += 20
            elif joined_slug and joined_slug in host_full_alnum:
                score += 14
            else:
                token_hits = sum(1 for t in tokens if t in host_full_alnum)
                score += token_hits * 6
                if token_hits == 0:
                    if clean_name.lower() not in title_low:
                        continue
                    score -= 4

            if path_low in ("", "/"):
                score += 6
            elif len([p for p in path_low.split("/") if p]) == 1:
                score += 2
            elif any(tok in path_low for tok in _ARTICLE_PATH_TOKENS):
                score -= 8

            if clean_name.lower() in title_low:
                score += 4
            if "official" in title_low or "official" in snippet_low:
                score += 2
            if raw_url.startswith("https://"):
                score += 1
            # Bonus if niche/product keyword shows up directly in the search snippet
            for kw in re.findall(r"[a-z]{4,}", f"{niche} {recent_news}".lower()):
                if kw not in _NAME_STOPWORDS and kw in f"{title_low} {snippet_low}":
                    score += 3
                    break

            if host.count(".") >= 2 and not host.startswith("www."):
                score -= 3

            root = _root_origin(raw_url)
            if root and score >= 4:
                prev = scored_candidates.get(root)
                if prev is None or score > prev[0]:
                    scored_candidates[root] = (score, title_str, snippet_str)

        if any(v[0] >= 18 for v in scored_candidates.values()):
            break

    # Verify the top 3 candidate domains against their live homepage text (strict 6s timeout)
    ranked_roots = sorted(scored_candidates.items(), key=lambda kv: kv[1][0], reverse=True)
    for root, (score, title_str, snippet_str) in ranked_roots[:3]:
        snap = fetch_page_snapshot(root, timeout=DEFAULT_HTTP_TIMEOUT, max_bytes=600_000)
        if snap.ok:
            rel_ok, _ = is_page_relevant_to_niche(
                snap.title or title_str,
                snap.body_text or snippet_str,
                niche=niche,
                recent_news=recent_news,
                lead_name=clean_name,
            )
            if not rel_ok:
                continue
        return root

    return ""


_SOCIAL_BAD_SEGMENTS = (
    "/p/", "/reel/", "/reels/", "/stories/", "/explore/", "/accounts/",
    "/share", "/sharer", "/intent/", "/hashtag/", "/tags/", "/tag/", "/tagged/",
    "/search", "/watch?", "/shorts/", "/login", "/signup", "/about", "/privacy",
    "/terms", "/channel/videos", "/home", "/discover", "/status/", "/i/",
    "linktr.ee", "linktree", "beacons.ai", "stan.store", "linkinbio",
    "/direct/", "/messages/", "/notifications/", "/compose/", "/download",
)

_SOCIAL_RESERVED_FIRST_SEGS = {
    "p", "reel", "reels", "stories", "explore", "intent", "share", "sharer",
    "search", "watch", "results", "feed", "tags", "tag", "tagged", "linktr.ee",
    "linktree", "beacons.ai", "stan.store", "linkinbio", "bio", "about",
    "privacy", "terms", "help", "support", "legal", "download", "accounts",
    "directory", "topics", "press", "blog", "developers", "business", "settings",
    "home", "login", "signup", "oauth", "api", "embed", "widget", "live",
    "playlist", "clip", "shorts", "direct", "messages", "notifications", "i",
    "compose", "hashtag", "channel", "c", "user", "tv",
}


def _is_valid_social_profile(url: str) -> bool:
    u = (url or "").strip()
    if not u.startswith(("http://", "https://")):
        return False
    low = u.lower()
    host = normalize_domain(u)
    if host not in {"instagram.com", "youtube.com", "tiktok.com", "x.com", "twitter.com"}:
        return False
    parsed = urlparse(u)
    path = parsed.path or ""
    if path in ("", "/"):
        return False
    if any(seg in low for seg in _SOCIAL_BAD_SEGMENTS):
        return False
    segs = [s.strip() for s in path.split("/") if s.strip()]
    if not segs:
        return False
    first = segs[0].lower().lstrip("@")
    if len(first) < 1 or (len(first) < 2 and not (host == "youtube.com" and first == "c")):
        return False
    # Allow YouTube /channel/<id>, /c/<name>, /user/<name> ONLY when a second segment exists
    if host == "youtube.com" and first in {"channel", "c", "user"}:
        return len(segs) >= 2
    # Instagram profiles are strictly top-level /<handle>/ (reject /<handle>/tagged/ or subpages)
    if host == "instagram.com" and len(segs) != 1:
        return False
    if first in _SOCIAL_RESERVED_FIRST_SEGS:
        return False
    # Reject generic domain-like paths accidentally parsed (e.g., instagram.com/example.com)
    if first.endswith((".ee", ".ai", ".store", ".com", ".net", ".org", ".io", ".co")):
        return False
    return True


def _pick_best_social(urls: list[str], name: str = "") -> str:
    """Rank Instagram > YouTube > TikTok > X/Twitter profile URLs."""
    tokens = _company_tokens(name) if name else []
    best_url = ""
    best_score = -1
    for raw in urls:
        clean = (raw or "").strip().split("?", 1)[0].rstrip("/")
        if not _is_valid_social_profile(clean):
            continue
        host = normalize_domain(clean)
        low_path = urlparse(clean).path.lower()
        score = 0
        if host == "instagram.com":
            score += 6
        elif host == "youtube.com":
            score += 5
        elif host == "tiktok.com":
            score += 4
        else:
            score += 3
        if tokens:
            hits = sum(1 for t in tokens if t in low_path)
            score += hits * 5
        if score > best_score:
            best_score = score
            best_url = clean
    return best_url


def find_social_url(
    name: str,
    niche: str = "",
    search_api_key: str = "",
    search_provider: str = "Auto",
) -> str:
    """Open-source web search fallback for a company/creator's Instagram/YouTube/TikTok/X profile."""
    clean_name = (name or "").strip()
    if not clean_name:
        return ""

    queries = [
        f'"{clean_name}" instagram youtube twitter',
        f"{clean_name} instagram" if not niche else f"{clean_name} {niche} instagram",
    ]
    tokens = _company_tokens(clean_name)
    candidates: list[str] = []
    for q in queries:
        rows, _ = search_web_results(
            q,
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=8,
        )
        for r in rows:
            u = r.get("url", "")
            if not _is_valid_social_profile(u):
                continue
            low_u = u.lower()
            low_t = (r.get("title") or "").lower()
            # Ensure it actually matches the brand/creator, not a random account
            if tokens and not (any(t in low_u for t in tokens) or any(t in low_t for t in tokens)):
                continue
            candidates.append(u)
        if candidates:
            break
    return _pick_best_social(candidates, name=clean_name)


def _is_valid_founder_social_profile(url: str) -> bool:
    """Validate a personal social profile URL (Instagram, X/Twitter, YouTube, TikTok, or LinkedIn /in/)."""
    u = (url or "").strip()
    if not u.startswith(("http://", "https://")):
        return False
    host = normalize_domain(u)
    if host == "linkedin.com":
        parsed = urlparse(u)
        segs = [s.strip() for s in parsed.path.split("/") if s.strip()]
        if len(segs) < 2 or segs[0].lower() != "in":
            return False
        handle = segs[1].lower()
        if len(handle) < 2 or handle in {"share", "dir", "pub", "search", "jobs", "company"}:
            return False
        return True
    return _is_valid_social_profile(u)


def _founder_name_tokens(founder_name: str) -> list[str]:
    primary = (founder_name or "").split("—", 1)[0].split(" - ", 1)[0].split(",", 1)[0].strip().lower()
    skip = {"dr", "mr", "mrs", "ms", "miss", "prof", "md", "phd", "jr", "sr", "ii", "iii"}
    return [t for t in re.findall(r"[a-z0-9]+", primary) if len(t) >= 2 and t not in skip]


def _normalize_social_profile_url(url: str) -> str:
    clean = (url or "").strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if not clean:
        return ""
    host = normalize_domain(clean)
    if host == "instagram.com":
        segs = [s.strip() for s in urlparse(clean).path.split("/") if s.strip()]
        if len(segs) == 1:
            return f"https://www.instagram.com/{segs[0]}/"
    return clean


def _social_tier(url: str) -> int:
    """Return strict priority tier: 1=Instagram, 2=X/Twitter/YouTube/TikTok, 3=LinkedIn /in/."""
    host = normalize_domain(url)
    if host == "instagram.com":
        return 1
    if host in {"x.com", "twitter.com", "youtube.com", "tiktok.com"}:
        return 2
    if host == "linkedin.com":
        return 3
    return 99


def find_founder_social_url(
    founder_name: str,
    company_name: str = "",
    company_social_url: str = "",
    is_creator: bool = False,
    search_api_key: str = "",
    search_provider: str = "Auto",
    fallback_linkedin_url: str = "",
    extra_candidates: Optional[list[str]] = None,
) -> str:
    """Search for a real founder/contact's personal social profile URL.

    Strict priority order:
    1. Personal Instagram (site:instagram.com "{founder_name}", then "{founder_name}" instagram)
    2. Personal X/Twitter, YouTube, or TikTok
    3. Personal LinkedIn (linkedin.com/in/...) fallback only
    """
    clean_fallback = _normalize_social_profile_url(fallback_linkedin_url)
    valid_fallback = clean_fallback if _is_valid_founder_social_profile(clean_fallback) else ""

    ok_founder, _ = has_known_founder_contact(founder_name)
    if not ok_founder:
        return valid_fallback

    tokens = _founder_name_tokens(founder_name)
    if not tokens:
        return valid_fallback

    clean_founder = founder_name.strip()
    clean_company = (company_name or "").strip()
    company_social_norm = _normalize_social_profile_url(company_social_url).rstrip("/").lower() if company_social_url else ""

    tier_best: dict[int, tuple[int, str]] = {}

    def _consider_candidates(rows: list[tuple[str, str, str]], require_name_match: bool = True) -> None:
        for raw_url, title, snippet in rows:
            clean = _normalize_social_profile_url(raw_url)
            if not _is_valid_founder_social_profile(clean):
                continue
            if not is_creator and company_social_norm and clean.rstrip("/").lower() == company_social_norm:
                continue

            tier = _social_tier(clean)
            if tier > 3:
                continue

            path_low = urlparse(clean).path.lower()
            title_low = (title or "").lower()
            snippet_low = (snippet or "").lower()

            path_hits = sum(1 for t in tokens if t in path_low)
            title_hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", title_low))
            snippet_hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", snippet_low))

            if require_name_match and path_hits == 0 and title_hits < len(tokens):
                # Allow full-name snippet match only when at least a title or path signal exists
                if not (title_hits >= 1 and snippet_hits >= len(tokens)):
                    continue

            score = path_hits * 6 + title_hits * 4 + snippet_hits * 2
            if clean_company and clean_company.lower() in f"{title_low} {snippet_low}":
                score += 3

            prev = tier_best.get(tier)
            if prev is None or score > prev[0]:
                tier_best[tier] = (score, clean)

    # Seed any already-known extra candidates (e.g. creator's YouTube/TikTok or pre-extracted social URL)
    if extra_candidates:
        _consider_candidates([(u, clean_founder, clean_company) for u in extra_candidates], require_name_match=False)

    # 1st choice: Dedicated Instagram-first search (runs even when LinkedIn already exists)
    ig_queries = [
        f'site:instagram.com "{clean_founder}"',
        f'"{clean_founder}" instagram',
    ]
    for q in ig_queries:
        rows, _ = search_web_results(
            q,
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=8,
        )
        _consider_candidates(
            [(r.get("url", ""), r.get("title", ""), r.get("snippet", "")) for r in rows]
        )
        if 1 in tier_best:
            return tier_best[1][1]

    # 2nd choice: Search X/Twitter, YouTube, TikTok if no Instagram profile was found
    if 2 not in tier_best:
        rows2, _ = search_web_results(
            f'"{clean_founder}" twitter OR x.com OR youtube OR tiktok',
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=8,
        )
        _consider_candidates(
            [(r.get("url", ""), r.get("title", ""), r.get("snippet", "")) for r in rows2]
        )

    if 1 in tier_best:
        return tier_best[1][1]
    if 2 in tier_best:
        return tier_best[2][1]

    # 3rd choice (fallback only): Personal LinkedIn (linkedin.com/in/...)
    if 3 in tier_best:
        return tier_best[3][1]
    if valid_fallback:
        return valid_fallback
    return ""


def _pick_best_linkedin(urls: list[str]) -> tuple[str, str]:
    """Return (founder_profile_url, company_page_url) from candidate URLs."""
    person_url = ""
    company_url = ""
    for raw in urls:
        u = (raw or "").strip().split("?", 1)[0].rstrip("/")
        low = u.lower()
        if "linkedin.com/in/" in low and not person_url:
            person_url = u
        elif "linkedin.com/company/" in low and not company_url:
            company_url = u
    return person_url, company_url


def _infer_primary_platform(lead: dict[str, Any]) -> str:
    for key in ("website_url", "social_url", "contact_source"):
        val = str(lead.get(key) or "").lower()
        if "instagram.com" in val:
            return "Instagram"
        if "youtube.com" in val or "youtu.be" in val:
            return "YouTube"
        if "tiktok.com" in val:
            return "TikTok"
        if "substack.com" in val:
            return "Substack"
        if "x.com" in val or "twitter.com" in val:
            return "X/Twitter"
        if "linkedin.com" in val:
            return "LinkedIn"
    return "social media"


def build_company_summary(
    lead: dict[str, Any],
    niche: str = "",
    snapshot: Optional[PageSnapshot] = None,
) -> str:
    """Build or refine a concise 1-2 sentence Company / Creator Summary (never blank)."""
    existing = re.sub(r"\s+", " ", str(lead.get("company_summary") or "").strip())
    is_creator = str(lead.get("lead_type") or "Startup").strip().lower() == "creator"
    effective_niche = (niche or str(lead.get("niche") or "their niche")).strip()
    recent_news = re.sub(r"\s+", " ", str(lead.get("recent_news") or "").strip())
    team_size = lead.get("team_size_estimate")
    followers = lead.get("follower_count")

    if existing:
        # Ensure startups explicitly mention headcount availability
        if not is_creator and not any(
            k in existing.lower() for k in ("employee", "headcount", "team size", "staff", "people")
        ):
            hc_note = (
                f"~{int(team_size)} employees"
                if isinstance(team_size, (int, float)) and team_size > 0
                else "headcount not publicly listed"
            )
            sep = "" if existing.endswith((".", "!", "?")) else "."
            return f"{existing}{sep} Team size: {hc_note}."
        return existing

    # Deterministic fallback when Agent 1 didn't return a summary
    if is_creator:
        platform = _infer_primary_platform(lead)
        if isinstance(followers, (int, float)) and followers > 0:
            f_text = f"~{_fmt_followers_short(int(followers))} followers/subscribers on {platform}"
        else:
            f_text = f"follower count not publicly listed on {platform}"
        s1 = f"{effective_niche} creator ({f_text})."
        if recent_news:
            s2 = recent_news if recent_news.endswith((".", "!", "?")) else recent_news + "."
            return f"{s1} {s2}"
        if snapshot and snapshot.ok and snapshot.meta_description:
            desc = snapshot.meta_description.strip().rstrip(".")
            return f"{s1} {desc[:140]}."
        return f"{s1} Active content presence in {effective_niche}."

    # Startup fallback
    hc_text = (
        f"~{int(team_size)} employees"
        if isinstance(team_size, (int, float)) and team_size > 0
        else "headcount not publicly listed"
    )
    if snapshot and snapshot.ok and snapshot.meta_description:
        what = snapshot.meta_description.strip().rstrip(".")[:140]
        s1 = f"{what} ({hc_text})."
    else:
        s1 = f"{effective_niche} brand/startup ({hc_text})."

    if recent_news:
        s2 = recent_news if recent_news.endswith((".", "!", "?")) else recent_news + "."
        return f"{s1} {s2}"
    return f"{s1} Funding stage and HQ not publicly listed."


def fill_missing_reasons(
    lead: dict[str, Any],
    snapshot: Optional[PageSnapshot] = None,
    niche: str = "",
) -> dict[str, Any]:
    """Ensure no outreach column is ever left blank — write explicit reasons when missing."""
    snap_blocked = bool(snapshot and not snapshot.ok and snapshot.error and any(
        tok in snapshot.error.lower() for tok in ("timeout", "timed out", "403", "401", "429", "network")
    ))

    lead["company_summary"] = build_company_summary(lead, niche=niche, snapshot=snapshot)

    if not str(lead.get("website_url") or "").strip():
        if lead.get("_domain_mismatch"):
            lead["website_url"] = "Not found — resolved domain did not match niche/product"
        elif snap_blocked:
            lead["website_url"] = "Not found — site blocked scraping (timeout/403)"
        else:
            lead["website_url"] = "Not found — no official website matched this niche"

    if not str(lead.get("social_url") or "").strip():
        lead["social_url"] = "Not found — no matching Instagram/social profile in search results"

    if not str(lead.get("contact_name") or "").strip():
        lead["contact_name"] = "Not found — founder contact not publicly listed"
        lead["contact_role"] = ""

    is_creator = str(lead.get("lead_type") or "Startup").strip().lower() == "creator"
    current_fs = str(lead.get("founder_social_url") or "").strip()
    if not current_fs or current_fs.lower().startswith("not found"):
        raw_social = str(lead.get("social_url") or "").strip()
        raw_source = str(lead.get("contact_source") or "").strip()
        raw_web = str(lead.get("website_url") or "").strip()
        if is_creator and raw_social and raw_social.startswith("http") and not raw_social.lower().startswith("not found"):
            lead["founder_social_url"] = raw_social
        elif is_creator and _is_valid_founder_social_profile(raw_source):
            lead["founder_social_url"] = raw_source
        elif is_creator and _is_valid_founder_social_profile(raw_web):
            lead["founder_social_url"] = raw_web
        elif _is_valid_founder_social_profile(raw_source):
            lead["founder_social_url"] = raw_source
        else:
            has_real_founder, _ = has_known_founder_contact(
                str(lead.get("contact_name") or ""),
                str(lead.get("contact_role") or ""),
            )
            if not has_real_founder:
                lead["founder_social_url"] = "Not found — founder contact not publicly listed"
            else:
                lead["founder_social_url"] = "Not found — no personal social profile listed for founder"

    if not str(lead.get("contact_source") or "").strip():
        lead["contact_source"] = "Not found — no LinkedIn or contact page publicly listed"

    if not str(lead.get("email") or "").strip():
        if snap_blocked:
            lead["email"] = "Not found — site blocked scraping (timeout/403)"
        else:
            lead["email"] = "Not found — no public email on site or search"

    return lead


def enrich_lead_contact(
    lead: dict[str, Any],
    search_api_key: str = "",
    search_provider: str = "Auto",
    pre_fetched_snapshot: Optional[PageSnapshot] = None,
    niche: str = "",
) -> tuple[dict[str, Any], Optional[PageSnapshot]]:
    """Enrich a lead with outreach-friendly public emails, Social / Instagram URL,
    and Founder LinkedIn / Contact Page fallback.

    a) Verifies the resolved domain matches the niche/product, then surfs homepage +
       /contact, /contact-us, /about (+ Substack /about & Linktree/Beacons) with strict
       6s timeouts — blocking privacy@/dpo@/legal@/support@/care@/noreply@/abuse@/dmca@.
    b) Runs targeted searches for outreach emails, Linktree/Beacons, LinkedIn, and socials.
    c) Fills explicit 'Not found — ...' reasons when fields genuinely aren't available.

    Returns (updated_lead, homepage_snapshot_for_agent_2).
    """
    lead_type = str(lead.get("lead_type") or "Startup").strip()
    is_creator = lead_type.lower() == "creator"
    company_name = str(lead.get("name") or "").strip()
    founder_name = str(lead.get("contact_name") or "").strip()
    if founder_name.lower().startswith("not found"):
        founder_name = ""
    recent_news = str(lead.get("recent_news") or "")
    url = str(lead.get("website_url") or "").strip()
    if url.lower().startswith("not found"):
        url = ""
    effective_niche = niche or str(lead.get("niche") or "")

    preferred_domain = normalize_domain(url) if url and not is_blocked_domain(url, allow_creator_platforms=False) else ""
    found_emails: list[str] = []
    if lead.get("email") and not str(lead["email"]).lower().startswith("not found") and not is_blocked_outreach_email(str(lead["email"])):
        found_emails.append(str(lead["email"]).strip().lower())

    person_linkedin = ""
    company_linkedin = ""
    if lead.get("contact_source") and str(lead["contact_source"]).startswith("http"):
        p_li, c_li = _pick_best_linkedin([str(lead["contact_source"])])
        person_linkedin = p_li or person_linkedin
        company_linkedin = c_li or company_linkedin

    social_candidates: list[str] = []
    if lead.get("social_url") and _is_valid_social_profile(str(lead["social_url"])):
        social_candidates.append(str(lead["social_url"]))
    if is_creator and url and _is_valid_social_profile(url):
        social_candidates.append(url)

    bio_links_to_fetch: list[str] = []
    working_contact_url = ""
    homepage_snapshot = pre_fetched_snapshot

    # (a) Crawl official site homepage + /contact, /contact-us, /about (strict 6s timeout)
    if url and preferred_domain:
        root = _root_origin(url)
        if homepage_snapshot is None:
            homepage_snapshot = fetch_page_snapshot(root or url, timeout=DEFAULT_HTTP_TIMEOUT)

        # Brand-domain relevance guard (stops e.g. protein bar 'David' matching davidofficial.net)
        if homepage_snapshot.ok and not is_creator:
            rel_ok, rel_reason = is_page_relevant_to_niche(
                homepage_snapshot.title,
                homepage_snapshot.body_text,
                niche=effective_niche,
                recent_news=recent_news,
                lead_name=company_name,
            )
            if not rel_ok:
                lead["_domain_mismatch"] = rel_reason
                lead["website_url"] = ""
                url = ""
                preferred_domain = ""
                homepage_snapshot = PageSnapshot(url=root or "", ok=False, error=rel_reason)

        if homepage_snapshot and homepage_snapshot.ok:
            found_emails.extend(homepage_snapshot.public_emails or ([homepage_snapshot.public_email] if homepage_snapshot.public_email else []))
            p_li, c_li = _pick_best_linkedin(homepage_snapshot.linkedin_urls)
            person_linkedin = person_linkedin or p_li
            company_linkedin = company_linkedin or c_li
            social_candidates.extend(homepage_snapshot.social_urls)
            bio_links_to_fetch.extend(homepage_snapshot.bio_link_urls)

        def _has_strong_outreach_email() -> bool:
            if not preferred_domain:
                return False
            first = re.findall(r"[a-z]+", founder_name.lower())[0] if founder_name and re.findall(r"[a-z]+", founder_name.lower()) else ""
            for em in found_emails:
                if "@" not in em or is_blocked_outreach_email(em):
                    continue
                loc, dom = em.split("@", 1)
                if dom == preferred_domain and (
                    (first and len(first) >= 3 and loc.startswith(first))
                    or loc in {"hello", "hi", "hey", "founder", "founders", "marketing", "partnerships", "collab"}
                ):
                    return True
            return False

        if root and preferred_domain and not _has_strong_outreach_email():
            for path in _ENRICHMENT_PATHS:
                page_url = urljoin(root + "/", path.lstrip("/"))
                snap = fetch_page_snapshot(page_url, timeout=DEFAULT_HTTP_TIMEOUT, max_bytes=700_000)
                if not snap.ok:
                    continue
                if "contact" in path and not working_contact_url:
                    working_contact_url = page_url
                if snap.public_emails:
                    found_emails.extend(snap.public_emails)
                elif snap.public_email:
                    found_emails.append(snap.public_email)
                p_li, c_li = _pick_best_linkedin(snap.linkedin_urls)
                person_linkedin = person_linkedin or p_li
                company_linkedin = company_linkedin or c_li
                social_candidates.extend(snap.social_urls)
                bio_links_to_fetch.extend(snap.bio_link_urls)
                if _has_strong_outreach_email() and social_candidates:
                    break
    elif url and is_creator:
        if homepage_snapshot is None:
            homepage_snapshot = fetch_page_snapshot(url, timeout=DEFAULT_HTTP_TIMEOUT)
        if homepage_snapshot.ok:
            found_emails.extend(homepage_snapshot.public_emails or [])
            social_candidates.extend(homepage_snapshot.social_urls)
            bio_links_to_fetch.extend(homepage_snapshot.bio_link_urls)
        if "substack.com" in url.lower():
            sub_root = _root_origin(url)
            if sub_root:
                about_snap = fetch_page_snapshot(sub_root + "/about", timeout=DEFAULT_HTTP_TIMEOUT, max_bytes=600_000)
                if about_snap.ok:
                    found_emails.extend(about_snap.public_emails or [])
                    social_candidates.extend(about_snap.social_urls)
                    bio_links_to_fetch.extend(about_snap.bio_link_urls)

    # (b) Targeted search for outreach email, LinkedIn, Linktree/Beacons, and socials
    search_queries: list[str] = []
    if company_name:
        if founder_name and founder_name.lower() not in {"unknown", "n/a", "founder", "ceo"}:
            search_queries.append(f'"{founder_name}" "{company_name}" email linkedin')
        else:
            search_queries.append(f'"{company_name}" email contact "reach out"')
        if is_creator or not found_emails:
            search_queries.append(f'"{company_name}" linktree beacons email instagram')

    for sq in search_queries:
        rows, _ = search_web_results(
            sq,
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=6,
        )
        snippet_blob = " ".join(f"{r.get('title', '')} {r.get('snippet', '')}" for r in rows)
        if snippet_blob:
            found_emails.extend(
                extract_all_public_emails(
                    snippet_blob,
                    preferred_domain=preferred_domain,
                    founder_name=founder_name,
                    is_creator=is_creator,
                )
            )
        row_urls = [r.get("url", "") for r in rows]
        p_li, c_li = _pick_best_linkedin(row_urls)
        person_linkedin = person_linkedin or p_li
        company_linkedin = company_linkedin or c_li
        social_candidates.extend([u for u in row_urls if _is_valid_social_profile(u)])

        for u in row_urls:
            low_u = u.lower()
            if not working_contact_url and preferred_domain and normalize_domain(u) == preferred_domain and "contact" in low_u:
                working_contact_url = u
            if any(b in low_u for b in ("linktr.ee/", "beacons.ai/", "stan.store/")):
                if u not in bio_links_to_fetch:
                    bio_links_to_fetch.append(u)
            if is_creator and "substack.com" in low_u:
                sub_root = _root_origin(u)
                if sub_root and (sub_root + "/about") not in bio_links_to_fetch:
                    bio_links_to_fetch.append(sub_root + "/about")

    # Surf up to 2 Linktree / Beacons / Substack About pages for BOTH emails & social links
    for bio_url in bio_links_to_fetch[:2]:
        bio_snap = fetch_page_snapshot(bio_url, timeout=DEFAULT_HTTP_TIMEOUT, max_bytes=500_000)
        if bio_snap.ok:
            found_emails.extend(bio_snap.public_emails or [])
            social_candidates.extend(bio_snap.social_urls)

    # Pick best Social / Instagram URL — fallback to open-source search if homepage had none
    best_social = _pick_best_social(social_candidates, name=company_name)
    if not best_social and company_name:
        best_social = find_social_url(
            name=company_name,
            niche=effective_niche,
            search_api_key=search_api_key,
            search_provider=search_provider,
        )
    lead["social_url"] = best_social

    # Pick highest-ranked outreach-friendly public email (skipping privacy@/dpo@/legal@/support@/care@)
    if found_emails:
        ranked = extract_all_public_emails(
            " ".join(found_emails),
            preferred_domain=preferred_domain,
            founder_name=founder_name,
            is_creator=is_creator,
        )
        lead["email"] = ranked[0] if ranked else ""
    else:
        existing_em = str(lead.get("email") or "").strip().lower()
        lead["email"] = "" if (not existing_em or existing_em.startswith("not found") or is_blocked_outreach_email(existing_em)) else existing_em

    # Populate LinkedIn / Contact Source fallback column BEFORE founder social fallback
    existing_source = str(lead.get("contact_source") or "").strip()
    if person_linkedin:
        lead["contact_source"] = person_linkedin
    elif working_contact_url:
        lead["contact_source"] = working_contact_url
    elif company_linkedin:
        lead["contact_source"] = company_linkedin
    elif existing_source and existing_source.startswith("http"):
        lead["contact_source"] = existing_source
    elif is_creator and (url or best_social):
        lead["contact_source"] = url or best_social
    else:
        lead["contact_source"] = ""

    # Populate Founder Social Media with strict priority:
    # 1. Personal Instagram -> 2. Personal X/Twitter/YouTube/TikTok -> 3. Personal LinkedIn (/in/)
    # Never skip Instagram lookup just because a LinkedIn URL already exists.
    existing_founder_social = _normalize_social_profile_url(str(lead.get("founder_social_url") or ""))
    if existing_founder_social and not _is_valid_founder_social_profile(existing_founder_social):
        existing_founder_social = ""
    if (
        not is_creator
        and existing_founder_social
        and best_social
        and existing_founder_social.rstrip("/").lower() == _normalize_social_profile_url(best_social).rstrip("/").lower()
    ):
        existing_founder_social = ""

    linkedin_fallback = person_linkedin or (
        lead["contact_source"] if _is_valid_founder_social_profile(lead["contact_source"]) else ""
    )

    if is_creator:
        # If Creator already has an Instagram URL in social_url or founder_social_url, use it directly
        creator_ig = ""
        for cand_u in (existing_founder_social, best_social, url):
            norm_u = _normalize_social_profile_url(cand_u)
            if norm_u and normalize_domain(norm_u) == "instagram.com" and _is_valid_founder_social_profile(norm_u):
                creator_ig = norm_u
                break
        if creator_ig:
            lead["founder_social_url"] = creator_ig
        else:
            extra = [u for u in (existing_founder_social, best_social, url) if u and _is_valid_founder_social_profile(u)]
            lead["founder_social_url"] = find_founder_social_url(
                founder_name=founder_name or company_name,
                company_name=company_name,
                company_social_url=best_social,
                is_creator=True,
                search_api_key=search_api_key,
                search_provider=search_provider,
                fallback_linkedin_url=linkedin_fallback,
                extra_candidates=extra,
            )
    elif existing_founder_social and normalize_domain(existing_founder_social) == "instagram.com":
        lead["founder_social_url"] = existing_founder_social
    else:
        extra = [existing_founder_social] if existing_founder_social else []
        lead["founder_social_url"] = find_founder_social_url(
            founder_name=founder_name,
            company_name=company_name,
            company_social_url=best_social,
            is_creator=False,
            search_api_key=search_api_key,
            search_provider=search_provider,
            fallback_linkedin_url=linkedin_fallback,
            extra_candidates=extra,
        )

    # Note: do NOT fill missing reasons before creator empty-URL guard checks raw emptiness in app.py
    # Call fill_missing_reasons() right after that guard (or when enrich_contacts=True in standalone usage).
    return lead, homepage_snapshot


# ---------------------------------------------------------------------------
# Agent 1: Discovery & Enrichment Agent
# ---------------------------------------------------------------------------

def run_discovery_agent(
    llm: LLMClient,
    niche: str,
    include_startups: bool,
    include_creators: bool,
    min_followers: int,
    max_followers: int,
    target_batch_size: int = 15,
    search_api_key: str = "",
    search_provider: str = "Auto",
    round_index: int = 0,
    exclude_hints: Optional[set[str]] = None,
    startup_quota: Optional[int] = None,
    creator_quota: Optional[int] = None,
    enrich_contacts: bool = True,
    require_known_founder: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run web searches and use Agent 1 LLM to extract structured raw lead candidates.

    Resolves real official websites (never keeping news/PR article URLs) and optionally
    enriches contact emails & LinkedIn / contact sources before returning.

    Returns (candidate_dicts, warnings).
    """
    warnings: list[str] = []
    want_startups = include_startups and (startup_quota is None or startup_quota > 0)
    want_creators = include_creators and (creator_quota is None or creator_quota > 0)

    if not (want_startups or want_creators):
        return [], warnings

    queries = build_discovery_queries(
        niche=niche,
        include_startups=want_startups,
        include_creators=want_creators,
        min_followers=min_followers,
        max_followers=max_followers,
        round_index=round_index,
    )

    search_results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for q in queries:
        rows, err = search_web_results(
            q,
            search_api_key=search_api_key,
            search_provider=search_provider,
            max_results=8,
        )
        if err:
            warnings.append(err)
        for row in rows:
            url = row.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                search_results.append(row)

    if not search_results:
        warnings.append("No web search results were returned. Try another query or add a Tavily/Serper API key.")
        return [], warnings

    # Keep prompt compact & cheap
    compact_lines = []
    for idx, r in enumerate(search_results[:42], start=1):
        compact_lines.append(
            f"[{idx}] Query: {r['query']}\n"
            f"    Title: {r['title']}\n"
            f"    URL: {r['url']}\n"
            f"    Snippet: {r['snippet'][:360]}"
        )
    search_digest = "\n".join(compact_lines)

    allowed_types = []
    if want_startups:
        allowed_types.append("Startup")
    if want_creators:
        allowed_types.append("Creator")

    balance_hint = ""
    if want_startups and want_creators:
        s_target = startup_quota if startup_quota is not None else (target_batch_size + 1) // 2
        c_target = creator_quota if creator_quota is not None else target_batch_size // 2
        balance_hint = f"Target a BALANCED split: roughly {s_target} Startup(s) and {c_target} Creator(s).\n"

    avoid_block = ""
    if exclude_hints:
        sample = sorted(list(exclude_hints))[:30]
        avoid_block = f"\nAlready seen (skip these): {', '.join(sample)}\n"

    founder_hint = ""
    if require_known_founder:
        founder_hint = (
            "IMPORTANT: Only return leads where a specific Founder, CEO, or Contact Person's "
            "real name is explicitly present in the search results (omit leads without a named person).\n"
        )

    system_prompt = (
        "You are Agent 1 (Lead Discovery & Enrichment Specialist) for LeadScout. "
        "Your job is to extract REAL, specific lead candidates strictly from the provided web search results. "
        "CRITICAL ANTI-HALLUCINATION & URL RULES:\n"
        "1. NEVER invent, guess, or fabricate emails (no guessing founder@domain.com). Leave email empty if not explicitly in a snippet.\n"
        "2. NEVER set website_url to a news, PR wire, blog, or directory URL "
        "(e.g., forbes.com, medium.com, newsbreak.com, prnewswire.com, substack.com, betakit.com, techcrunch.com, "
        "axios.com, indiatimes.com, startupfounderstories.com, crunchbase.com, vidiq.com). "
        "For Startups, leave website_url EMPTY if only a news article URL appeared — our resolver will look up the real official domain.\n"
        "3. Extract the actual startup brand or creator mentioned inside listicles/news articles, never the publisher or funding database (no Seedtable, FundedIQ, Crunchbase, CapSignal).\n"
        "4. NEVER invent generic/placeholder contact names like 'Tennis Influencer', 'Seedtable Team', 'Lead Analyst', 'Yoga Creator', 'Editor', 'Marathon Runner', or 'Unknown'. Use a real person's name from the snippet, or leave contact_name empty.\n"
        "5. Skip well-known giants/unicorns (e.g., Strava, FanDuel, Nike, Gymshark, Whoop, Peloton, DraftKings, Calm, Headspace).\n"
        "6. Prefer the Founder/CEO/Co-Founder as contact_name/contact_role; fall back to a Marketing Lead/Head of Growth if needed.\n"
        "7. Populate company_summary with a concise 1-2 sentence snapshot: for Startups include what they sell/do, estimated employee count/team size (or 'headcount not publicly listed'), latest funding round/growth stage, and HQ/region; for Creators include core niche, approximate follower/subscriber count, primary platform, and recent milestone.\n"
        "8. Populate raw_signals with any snippet mentions of funding stage, headcount/employee count, valuation, or in-house marketing/copywriters "
        "so downstream deterministic Python rules can filter accurately.\n"
        "9. Only output leads matching the requested lead_type(s)."
    )

    user_prompt = (
        f"Niche / Industry: {niche}\n"
        f"Allowed lead types: {', '.join(allowed_types)}\n"
        f"{balance_hint}"
        f"{founder_hint}"
        f"Creator follower target range: {min_followers:,} to {max_followers:,}\n"
        f"Extract up to {target_batch_size} strong, distinct candidate leads from the search results below.\n"
        f"{avoid_block}\n"
        f"WEB SEARCH RESULTS:\n{search_digest}"
    )

    batch = llm.generate_json(system_prompt, user_prompt, DiscoveryBatch)
    candidates = [item.model_dump() for item in batch.leads]

    # Enforce allowed types strictly in Python & resolve real official websites concurrently (max_workers=4)
    allowed_set = {t.lower() for t in allowed_types}

    def _resolve_one(c: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        name = str(c.get("name") or "").strip()
        ltype = str(c.get("lead_type") or "").strip()
        if not name or ltype.lower() not in allowed_set:
            return None, None

        raw_url = str(c.get("website_url") or "").strip()
        is_creator = ltype.lower() == "creator"
        warn_msg: Optional[str] = None

        if is_creator:
            if raw_url and not is_valid_official_url(raw_url, lead_type="Creator"):
                raw_url = ""
            c["website_url"] = raw_url
        else:
            if not raw_url or not is_valid_official_url(raw_url, lead_type="Startup"):
                official_url = resolve_official_website(
                    company_name=name,
                    niche=niche,
                    recent_news=str(c.get("recent_news") or ""),
                    search_api_key=search_api_key,
                    search_provider=search_provider,
                )
                c["website_url"] = official_url
                if not official_url:
                    warn_msg = f"Skipped news/PR URL for '{name}' — could not resolve a niche-matching official website."
            else:
                c["website_url"] = _root_origin(raw_url)

        if enrich_contacts:
            c, snap = enrich_lead_contact(
                c,
                search_api_key=search_api_key,
                search_provider=search_provider,
                niche=niche,
            )
            c = fill_missing_reasons(c, snap, niche=niche)

        return c, warn_msg

    resolved_candidates: list[dict[str, Any]] = []
    if candidates:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_resolve_one, c) for c in candidates]
            for fut in as_completed(futures):
                try:
                    res, warn_msg = fut.result()
                    if warn_msg:
                        warnings.append(warn_msg)
                    if res is not None:
                        resolved_candidates.append(res)
                except Exception as exc:
                    warnings.append(f"Candidate resolution error: {exc}")

    return resolved_candidates, warnings


# ---------------------------------------------------------------------------
# Agent 2: Copy Audit & Icebreaker Agent
# ---------------------------------------------------------------------------

def run_copy_audit_agent(
    llm: LLMClient,
    lead: dict[str, Any],
    snapshot: PageSnapshot,
    niche: str,
) -> CopyAuditResult:
    """Audit an approved lead's landing page/bio and write a 2-sentence personalized icebreaker."""
    system_prompt = (
        "You are Agent 2 (Conversion Copy Audit & Cold Outreach Specialist) for LeadScout. "
        "You audit real landing pages or creator bios for ONE specific, actionable copywriting weak spot "
        "and draft a natural, human, non-salesy 2-sentence icebreaker.\n"
        "RULES:\n"
        "- copy_audit_hook: Concise, concrete, specific (max 30 words). Reference actual headline/CTA/email-capture observations when available. "
        "Never use generic filler like 'improve your SEO'.\n"
        "- icebreaker: EXACTLY 2 natural sentences. Sentence 1 references their recent news, funding, launch, or content. "
        "Sentence 2 lightly points out the copy audit angle with curiosity (no hard pitch, no 'I help brands...', no hype)."
    )

    user_prompt = (
        f"Niche: {niche}\n"
        f"Lead Name: {lead.get('name', '')}\n"
        f"Type: {lead.get('lead_type', '')}\n"
        f"Contact: {lead.get('contact_name', '')} ({lead.get('contact_role', '')})\n"
        f"Recent News / Content: {lead.get('recent_news', '') or 'Growing presence in ' + niche}\n"
        f"Website / Profile URL: {lead.get('website_url', '')}\n\n"
        f"FETCHED PAGE SNAPSHOT:\n{snapshot.to_prompt_summary()}"
    )

    return llm.generate_json(system_prompt, user_prompt, CopyAuditResult)
