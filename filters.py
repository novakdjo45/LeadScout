"""Deterministic Python filters for LeadScout (zero AI calls).

Includes:
- Canonical dedup-key generation & DuplicateTracker
- Team-size, unicorn/enterprise, in-house copywriter, and follower-range rules
- Email syntax + DNS MX record validation (+ optional ZeroBounce / Hunter API verification)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import dns.exception
import dns.resolver
import requests

from storage import LeadStorage, build_name_dedup_key, normalize_company_name

# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------

CREATOR_PLATFORMS = {
    "instagram.com": "instagram",
    "tiktok.com": "tiktok",
    "youtube.com": "youtube",
    "youtu.be": "youtube",
    "x.com": "x",
    "twitter.com": "x",
    "linkedin.com": "linkedin",
    "substack.com": "substack",
    "threads.net": "threads",
    "twitch.tv": "twitch",
    "pinterest.com": "pinterest",
    "beehiiv.com": "beehiiv",
}

# News, PR wires, blogs, funding aggregators, and directories that must NEVER
# be saved as a startup's official website URL.
NEWS_PR_BLOCKED_DOMAINS = {
    # Major news / business / tech press
    "forbes.com", "medium.com", "newsbreak.com", "prnewswire.com", "substack.com",
    "betakit.com", "techcrunch.com", "indiatimes.com", "etindiatimes.com",
    "startupfounderstories.com", "axios.com", "startuphealth.com", "businesswire.com",
    "globenewswire.com", "accesswire.com", "einpresswire.com", "prweb.com",
    "newswire.com", "bloomberg.com", "reuters.com", "cnbc.com", "businessinsider.com",
    "insider.com", "inc.com", "fastcompany.com", "entrepreneur.com", "venturebeat.com",
    "wired.com", "theverge.com", "mashable.com", "wsj.com", "ft.com", "nytimes.com",
    "washingtonpost.com", "theguardian.com", "bbc.com", "bbc.co.uk", "cnn.com",
    "yahoo.com", "msn.com", "apnews.com", "usatoday.com", "time.com", "fortune.com",
    "economist.com", "hbr.org", "quartz.com", "qz.com", "vox.com", "slate.com",
    "theinformation.com", "geekwire.com", "siliconangle.com", "tech.eu", "eu-startups.com",
    "sifted.eu", "yourstory.com", "inc42.com", "entrackr.com", "vccircle.com",
    "livemint.com", "moneycontrol.com", "thehindu.com", "hindustantimes.com",
    "financialexpress.com", "business-standard.com", "finsmes.com", "techfundingnews.com",
    "vcnewsdaily.com", "pulse2.com", "refreshmiami.com", "builtinchicago.org",
    "builtinnyc.com", "builtin.com", "alleywatch.com", "dot.la", "hypepotamus.com",
    "athletechnews.com", "welltodoglobal.com", "fitt.co", "modernretail.co", "glossy.co",
    "adweek.com", "digiday.com", "beehiiv.com", "wordpress.com", "blogspot.com",
    "ghost.io", "tumblr.com", "hashnode.dev", "dev.to",
    # Startup databases, directories, listicles & B2B data brokers
    "crunchbase.com", "pitchbook.com", "tracxn.com", "cbinsights.com", "wellfound.com",
    "angel.co", "ycombinator.com", "producthunt.com", "f6s.com", "vcbacked.co",
    "fundedstartupsdaily.com", "startupblink.com", "growjo.com", "seedtable.com",
    "fundediq.co", "capsignalsports.com", "zoominfo.com",
    "apollo.io", "rocketreach.co", "signalhire.com", "lusha.com", "owler.com",
    "dealroom.co", "pitchwall.co", "betalist.com", "failory.com", "explodingtopics.com",
    "g2.com", "capterra.com", "trustpilot.com", "glassdoor.com", "indeed.com",
    "ziprecruiter.com", "levels.fyi", "wikipedia.org", "wikimedia.org", "wikidata.org",
    "reddit.com", "quora.com", "sec.gov", "bloomberg.net", "marketwatch.com",
    "seekingalpha.com", "fool.com", "benzinga.com", "barrons.com",
    # Creator listicles / analytics aggregators
    "vidiq.com", "orbitvibe.com", "feedspot.com", "modash.io", "hypeauditor.com",
    "socialblade.com", "collabstr.com", "influencermarketinghub.com", "grin.co",
    "aspire.io", "heepsy.com", "upfluence.com", "nofilter.com", "brandwatch.com",
    "favikon.com", "starngage.com", "inbeat.co", "sproutsocial.com", "hootsuite.com",
    "notion.site", "linktr.ee", "beacons.ai", "stan.store",
    # Social & general web platforms (blocked when resolving a startup's official domain)
    "google.com", "bing.com", "duckduckgo.com", "facebook.com", "apple.com",
    "play.google.com", "apps.apple.com", "amazon.com", "spotify.com",
    "podcasts.apple.com", "soundcloud.com", "github.com",
}

SOCIAL_ONLY_DOMAINS = set(CREATOR_PLATFORMS.keys())

SOCIAL_RESERVED_SEGMENTS = {
    "p", "reel", "reels", "stories", "explore", "watch", "channel", "c", "user",
    "shorts", "in", "company", "posts", "share", "hashtag", "search", "about",
    "home", "login", "signup", "feed", "video",
}


def _host_matches_set(host: str, domain_set: set[str]) -> bool:
    if not host:
        return False
    h = host.lower().strip(".")
    if h in domain_set:
        return True
    for blocked in domain_set:
        if h.endswith("." + blocked):
            return True
    return False


def is_blocked_domain(url_or_domain: str, allow_creator_platforms: bool = False) -> bool:
    """Return True if URL belongs to a news, PR wire, blog, directory, or aggregator domain.

    When allow_creator_platforms is False (default, used for Startups), social networks
    like linkedin.com/youtube.com/instagram.com/substack.com are also treated as blocked
    so we always resolve a startup's actual official website.
    """
    host = normalize_domain(url_or_domain)
    if not host:
        return True
    if not allow_creator_platforms:
        if _host_matches_set(host, NEWS_PR_BLOCKED_DOMAINS) or _host_matches_set(host, SOCIAL_ONLY_DOMAINS):
            return True
        return False
    # For creators, allow social/creator platforms (except pure listicle/news sites)
    if _host_matches_set(host, SOCIAL_ONLY_DOMAINS):
        return False
    return _host_matches_set(host, NEWS_PR_BLOCKED_DOMAINS)


def is_valid_official_url(url: str, lead_type: str = "Startup") -> bool:
    """Check whether a URL is acceptable to store as Website / Profile URL for a lead."""
    host = normalize_domain(url)
    if not host or "." not in host:
        return False
    is_creator = str(lead_type).strip().lower() == "creator"
    return not is_blocked_domain(host, allow_creator_platforms=is_creator)


def normalize_domain(url: str) -> str:
    """Return a clean lowercase registrable-like host without 'www.' or paths."""
    if not url:
        return ""
    candidate = url.strip()
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    try:
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower().strip(".")
        if host.startswith("www."):
            host = host[4:]
        if host.startswith("m."):
            host = host[2:]
        return host
    except Exception:
        return ""


def extract_creator_handle(url: str, fallback_name: str = "") -> str:
    """Extract a normalized 'platform:handle' key from a creator profile URL."""
    if url:
        candidate = url.strip()
        if not candidate.startswith(("http://", "https://")):
            candidate = "https://" + candidate
        try:
            parsed = urlparse(candidate)
            host = (parsed.hostname or "").lower().strip(".")
            if host.startswith("www."):
                host = host[4:]
            if host.startswith("m."):
                host = host[2:]

            # Handle Substack subdomains like janedoe.substack.com
            if host.endswith(".substack.com") and host != "substack.com":
                sub = host.replace(".substack.com", "").strip(".")
                if sub:
                    return f"substack:{sub}"

            platform = CREATOR_PLATFORMS.get(host)
            if platform:
                segments = [s.strip() for s in parsed.path.split("/") if s.strip()]
                for seg in segments:
                    seg_low = seg.lower().lstrip("@")
                    if seg_low in SOCIAL_RESERVED_SEGMENTS:
                        continue
                    if seg.startswith("@") or seg_low:
                        return f"{platform}:{seg_low}"
        except Exception:
            pass

    slug = re.sub(r"[^a-z0-9]+", "", fallback_name.lower())
    return f"creator:{slug}" if slug else ""


def build_dedup_key(name: str, lead_type: str, website_url: str) -> str:
    """Create a deterministic cross-run uniqueness key for a startup or creator."""
    domain = normalize_domain(website_url)
    is_creator = str(lead_type).strip().lower() == "creator"

    if is_creator or domain in CREATOR_PLATFORMS or domain.endswith(".substack.com"):
        handle = extract_creator_handle(website_url, fallback_name=name)
        if handle:
            return f"handle:{handle}"

    if domain and domain not in CREATOR_PLATFORMS:
        return f"domain:{domain}"

    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return f"name:{slug}" if slug else ""


_CONTACT_HONORIFICS = {
    "dr", "mr", "mrs", "ms", "miss", "prof", "professor", "coach",
    "md", "phd", "rd", "rn", "cpt", "dc", "nd", "do", "esq", "jr", "sr", "ii", "iii",
}


def build_contact_dedup_key(contact_name: str) -> str:
    """Normalize a real person's name into a dedup key so e.g. 'Dr. Dominic Ng' and
    'Dominic Ng, MD' are never saved twice under two different page URLs.

    Returns '' for empty, 'Not found', generic/placeholder, or single-word names.
    """
    raw = (contact_name or "").strip()
    if not raw or raw.lower().startswith("not found"):
        return ""
    is_gen, _ = is_generic_contact_name(raw)
    if is_gen:
        return ""
    # Strip trailing credentials after comma (e.g. "Dominic Ng, MD")
    primary = raw.split(",", 1)[0]
    tokens = [
        t for t in re.findall(r"[a-z]+", primary.lower())
        if len(t) >= 2 and t not in _CONTACT_HONORIFICS
    ]
    if len(tokens) < 2:
        return ""
    return f"contact:{' '.join(tokens[:4])}"


class DuplicateTracker:
    """Tracks seen domains/handles/company names/contact names both across runs (SQLite) and within the active run."""

    def __init__(self, storage: LeadStorage) -> None:
        self.storage = storage
        self.batch_seen: set[str] = set()
        self.contact_seen: set[str] = set()
        self.name_seen: set[str] = set()
        # Seed known real contact names and normalized company/creator names from existing saved leads
        for row in storage.list_leads(limit=5000):
            ck = build_contact_dedup_key(str(row.get("contact_name") or ""))
            if ck:
                self.contact_seen.add(ck)
            nk = build_name_dedup_key(str(row.get("name") or ""))
            if nk:
                self.name_seen.add(nk)

    def is_duplicate(self, dedup_key: str) -> bool:
        if not dedup_key:
            return False
        if dedup_key in self.batch_seen:
            return True
        return self.storage.is_seen(dedup_key)

    def is_duplicate_name(self, name: str) -> bool:
        nk = build_name_dedup_key(name)
        if not nk:
            return False
        return nk in self.name_seen or self.storage.is_name_seen(name)

    def is_duplicate_contact(self, contact_name: str) -> bool:
        ck = build_contact_dedup_key(contact_name)
        if not ck:
            return False
        return ck in self.contact_seen or self.storage.is_seen(ck)

    def mark_batch_seen(self, dedup_key: str, contact_name: str = "", name: str = "") -> None:
        if dedup_key:
            self.batch_seen.add(dedup_key)
        ck = build_contact_dedup_key(contact_name)
        if ck:
            self.contact_seen.add(ck)
        nk = build_name_dedup_key(name)
        if nk:
            self.name_seen.add(nk)


# ---------------------------------------------------------------------------
# Team-size, unicorn, in-house copywriter & follower-range exclusion filter
# ---------------------------------------------------------------------------

@dataclass
class FilterRules:
    exclude_unicorns: bool = True
    max_team_size: int = 50
    exclude_inhouse_copywriters: bool = True
    min_followers: int = 100_000
    max_followers: int = 800_000
    require_known_founder: bool = False


UNICORN_KEYWORDS = (
    "unicorn",
    "fortune 500",
    "fortune 100",
    "s&p 500",
    "publicly traded",
    "public company",
    "nasdaq:",
    "nyse:",
    "nasdaq",
    "nyse",
    "multinational conglomerate",
    "global enterprise",
    "billion-dollar",
    "billion dollar",
    "$1b valuation",
    "$1 billion valuation",
    "valued at over $1",
    "series d",
    "series e",
    "series f",
    "series g",
    "decacorn",
    "1,000+ employees",
    "1000+ employees",
    "500+ employees",
    "subsidiary of",
    "acquired by amazon",
    "acquired by google",
    "acquired by meta",
    "acquired by microsoft",
    "acquired by apple",
    "acquired by nestle",
    "acquired by unilever",
    "acquired by p&g",
)

# Well-known giants, public companies, and unicorns that should always be skipped
# when "Exclude unicorns / enterprises" is enabled.
KNOWN_GIANTS_NAMES = {
    "strava", "fanduel", "draftkings", "nike", "adidas", "puma", "under armour",
    "lululemon", "gymshark", "peloton", "whoop", "oura", "fitbit", "garmin",
    "espn", "bleacher report", "barstool sports", "fanatics", "decathlon", "reebok",
    "new balance", "asics", "hoka", "alo yoga", "equinox", "crossfit", "soulcycle",
    "classpass", "calm", "headspace", "noom", "myfitnesspal", "betterhelp", "hims",
    "hers", "teladoc", "zocdoc", "one medical", "ag1", "athletic greens", "liquid iv",
    "liquid i.v.", "celsius", "red bull", "monster energy", "gatorade",
    "optimum nutrition", "myprotein", "23andme", "dexcom", "abbott", "pfizer",
    "moderna", "johnson & johnson", "unilever", "nestle", "procter & gamble",
    "pepsico", "coca-cola", "danone", "cvs", "walgreens", "sephora", "ulta",
    "glossier", "ritual", "thorne", "eight sleep", "google", "meta", "facebook",
    "instagram", "apple", "amazon", "microsoft", "netflix", "spotify", "uber",
    "airbnb", "stripe", "shopify", "salesforce", "hubspot", "openai", "anthropic",
    "tesla", "disney", "sony", "nvidia", "paypal", "robinhood", "coinbase",
    "doordash", "instacart", "tiktok", "bytedance", "youtube", "snapchat",
    "pinterest", "reddit", "linkedin", "twitter", "seedtable", "fundediq",
}

KNOWN_GIANTS_DOMAINS = {
    "strava.com", "fanduel.com", "fanduel.ca", "fanduelsportsnetwork.com",
    "draftkings.com", "nike.com", "adidas.com", "puma.com", "underarmour.com",
    "lululemon.com", "gymshark.com", "onepeloton.com", "peloton.com", "whoop.com",
    "ouraring.com", "fitbit.com", "garmin.com", "espn.com", "fanatics.com",
    "reebok.com", "newbalance.com", "asics.com", "hoka.com", "aloyoga.com",
    "equinox.com", "calm.com", "headspace.com", "noom.com", "myfitnesspal.com",
    "betterhelp.com", "hims.com", "forhers.com", "teladochealth.com", "zocdoc.com",
    "drinkag1.com", "athleticgreens.com", "redbull.com", "gatorade.com",
    "myprotein.com", "23andme.com", "dexcom.com", "pfizer.com", "modernatx.com",
    "unilever.com", "nestle.com", "pepsico.com", "coca-cola.com", "danone.com",
    "cvs.com", "walgreens.com", "sephora.com", "ulta.com", "glossier.com",
    "thorne.com", "eightsleep.com", "netflix.com", "uber.com", "airbnb.com",
    "stripe.com", "shopify.com", "salesforce.com", "hubspot.com", "tesla.com",
    "paypal.com", "robinhood.com", "coinbase.com", "doordash.com", "instacart.com",
}

GENERIC_CONTACT_WORDS = {
    "team", "creator", "creators", "influencer", "influencers", "analyst",
    "analysts", "editor", "editors", "editorial", "runner", "runners", "unknown",
    "admin", "staff", "placeholder", "anonymous", "various", "newsroom",
    "contributor", "author", "desk", "representative", "spokesperson",
    "skater", "blogger", "youtuber", "podcaster", "athlete", "player",
    "n/a", "tbd", "tba", "none", "generic",
}

_NICHE_COMMON_STOPWORDS = {
    "and", "for", "the", "with", "new", "top", "best", "pro", "hub", "lab", "hq",
}


def is_generic_contact_name(contact_name: str, company_name: str = "", niche: str = "") -> tuple[bool, str]:
    """Detect placeholder/made-up contact names (e.g., 'Seedtable Team', 'Tennis Influencer').

    Returns (is_generic, reason). Empty string returns (False, '') so legitimate startups
    discovered without a listed founder name aren't falsely rejected here.
    """
    raw = (contact_name or "").strip()
    if not raw or raw.lower().startswith("not found"):
        return False, ""

    low = raw.lower()
    if low in {"n/a", "none", "tbd", "tba", "unknown", "na", "-"}:
        return True, f"Generic/placeholder contact name: '{raw}'"

    tokens = [t for t in re.findall(r"[a-z0-9/]+", low) if t]
    for tok in tokens:
        if tok in GENERIC_CONTACT_WORDS:
            return True, f"Generic/placeholder contact name: '{raw}' (contains '{tok}')"

    # Reject if contact_name literally equals company_name + generic suffix or equals company_name
    comp_low = (company_name or "").strip().lower()
    if comp_low and low == comp_low and len(tokens) <= 3:
        # Allow if it's a Creator whose name IS their personal channel/brand name (checked by caller)
        pass

    # Reject if contact_name is made up of niche words (e.g., 'Sports Creator', 'Health & Wellness')
    niche_tokens = {
        w for w in re.findall(r"[a-z0-9]+", (niche or "").lower())
        if len(w) >= 4 and w not in _NICHE_COMMON_STOPWORDS
    }
    if niche_tokens and tokens:
        if len(tokens) == 1 and tokens[0] in niche_tokens:
            return True, f"Contact name matches niche keyword: '{raw}'"
        if all(t in niche_tokens for t in tokens):
            return True, f"Contact name matches niche keywords: '{raw}'"

    return False, ""


def is_known_giant(name: str, url: str = "") -> tuple[bool, str]:
    """Return (True, reason) if company name or domain belongs to a known giant/unicorn."""
    clean_name = re.sub(r"\s+", " ", (name or "").strip().lower())
    # Strip corporate suffixes
    clean_core = re.sub(r"\b(inc|llc|ltd|corp|co|company|official|group)\b\.?", "", clean_name).strip()
    if clean_name in KNOWN_GIANTS_NAMES or clean_core in KNOWN_GIANTS_NAMES:
        return True, f"Known giant/unicorn brand: '{name}'"
    for giant in KNOWN_GIANTS_NAMES:
        if len(giant) >= 5 and re.search(rf"\b{re.escape(giant)}\b", clean_core):
            return True, f"Known giant/unicorn brand: '{giant}'"

    host = normalize_domain(url)
    if host and _host_matches_set(host, KNOWN_GIANTS_DOMAINS):
        return True, f"Known giant/unicorn domain: '{host}'"
    return False, ""

INHOUSE_COPYWRITER_KEYWORDS = (
    "in-house copywriter",
    "in house copywriter",
    "in-house copy team",
    "copywriting team",
    "senior copywriter",
    "lead copywriter",
    "principal copywriter",
    "brand copywriter",
    "director of copywriting",
    "head of copy",
    "content & copy team",
    "large marketing team",
    "global marketing team",
    "global marketing department",
    "vp of brand marketing",
    "vp of global marketing",
    "50+ marketers",
    "full-service internal agency",
)

_EMPLOYEE_RANGE_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*|\d+)\s*(?:-|to|–)\s*(\d{1,3}(?:,\d{3})*|\d+)\s*\+?\s*(?:employees|staff|team members|people|workers|headcount)\b",
    re.IGNORECASE,
)
_EMPLOYEE_SINGLE_RE = re.compile(
    r"\b(?:team\s+of|over|more\s+than|nearly|about|around|approx\.?|roughly|~)?\s*(\d{1,3}(?:,\d{3})*|\d+)\s*\+?\s*(?:employees|full[- ]time employees|staff|team members|headcount)\b",
    re.IGNORECASE,
)
_FOLLOWER_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*([kmb])?\s*(?:followers|subscribers|subs)\b",
    re.IGNORECASE,
)


def _to_int(num_str: str) -> Optional[int]:
    try:
        return int(num_str.replace(",", "").strip())
    except ValueError:
        return None


def parse_follower_count(value: Any) -> Optional[int]:
    """Parse integer follower counts from ints, strings like '250k' / '1.2M', or snippets."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if value > 0 else None
    text = str(value).strip().lower().replace(",", "")
    if not text:
        return None
    # Direct shorthand like "250k" or "1.4m"
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmb])?\+?", text)
    if not m:
        m = _FOLLOWER_RE.search(text)
    if not m:
        return None
    base = float(m.group(1))
    suffix = (m.group(2) or "").lower()
    mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix, 1)
    return int(base * mult)


def estimate_team_size_from_text(text: str) -> Optional[int]:
    """Extract the highest conservative team-size figure mentioned in metadata/snippets."""
    if not text:
        return None
    # Check ranges first: use lower bound for conservative filtering (e.g., 51-200 -> 51)
    for m in _EMPLOYEE_RANGE_RE.finditer(text):
        low = _to_int(m.group(1))
        high = _to_int(m.group(2))
        if low is not None and high is not None and high >= low and high < 5_000_000:
            return low
    for m in _EMPLOYEE_SINGLE_RE.finditer(text):
        val = _to_int(m.group(1))
        if val is not None and 1 <= val < 5_000_000:
            return val
    return None


_ROLE_ONLY_WORDS = {
    "founder", "founders", "cofounder", "co-founder", "ceo", "cto", "coo",
    "cfo", "cmo", "president", "vp", "director", "head", "lead", "leader",
    "manager", "marketing", "growth", "owner", "partner", "creator", "admin",
    "contact", "representative", "spokesperson", "team", "staff", "editor",
    "unknown", "not", "found", "listed", "publicly", "available", "none",
    "na", "n", "a", "tbd", "tba", "co", "of", "and", "the",
}


def has_known_founder_contact(contact_name: str, contact_role: str = "") -> tuple[bool, str]:
    """Return (True, '') only when contact_name contains an actual person's name.

    Rejects empty strings, 'Unknown', 'Founder', 'Not found', strings starting with
    'Not found —' (or 'Not found -'), generic placeholders, and role-only titles.
    """
    raw = (contact_name or "").strip()
    if not raw:
        role_str = (contact_role or "").strip()
        label = role_str if role_str else "(empty)"
        return False, f"No known founder/contact name ({label})"

    low = raw.lower()
    if low in {"unknown", "founder", "not found", "n/a", "na", "none", "tbd", "tba", "-"}:
        return False, f"No known founder/contact name ('{raw}')"
    if low.startswith("not found"):
        return False, f"No known founder/contact name ('{raw}')"

    name_part = raw.split("—", 1)[0].split(" - ", 1)[0].strip()
    if not name_part:
        return False, f"No known founder/contact name ('{raw}')"

    is_gen, gen_reason = is_generic_contact_name(name_part)
    if is_gen:
        return False, gen_reason

    tokens = re.findall(r"[a-z]+", name_part.lower())
    if not tokens:
        return False, f"No known founder/contact name ('{raw}')"

    if all(tok in _ROLE_ONLY_WORDS for tok in tokens):
        return False, f"Contact name is a role/placeholder, not a person ('{raw}')"

    return True, ""


def evaluate_exclusions(lead: dict[str, Any], rules: FilterRules, niche: str = "") -> tuple[bool, str]:
    """Apply deterministic Python exclusion rules before calling Agent 2.

    Returns (passed, reason).
    """
    name = str(lead.get("name") or "").strip()
    url = str(lead.get("website_url") or "").strip()
    contact_name = str(lead.get("contact_name") or "").strip()
    contact_role = str(lead.get("contact_role") or "").strip()
    effective_niche = niche or str(lead.get("niche") or "")
    lead_type = str(lead.get("lead_type") or "Startup").strip().lower()
    text_blob = " ".join(
        str(lead.get(k) or "")
        for k in ("name", "recent_news", "raw_signals", "contact_role", "website_url")
    ).lower()

    # 0. Block generic/made-up contact names (e.g., 'Seedtable Team', 'Tennis Influencer')
    is_gen, gen_reason = is_generic_contact_name(contact_name, company_name=name, niche=effective_niche)
    if is_gen:
        return False, gen_reason

    # 0b. Optional strict known founder / contact name requirement
    if rules.require_known_founder:
        has_founder, founder_reason = has_known_founder_contact(contact_name, contact_role)
        if not has_founder:
            return False, founder_reason

    # 1. Creator follower-range check
    if lead_type == "creator":
        followers = parse_follower_count(lead.get("follower_count"))
        if followers is None:
            followers = parse_follower_count(text_blob)
        if followers is not None:
            lead["follower_count"] = followers
            if followers < rules.min_followers:
                return False, f"Creator below follower range ({followers:,} < {rules.min_followers:,})"
            if followers > rules.max_followers:
                return False, f"Creator above follower range ({followers:,} > {rules.max_followers:,})"

    # 2. Unicorn / large enterprise / known giant exclusion
    if rules.exclude_unicorns:
        is_giant, giant_reason = is_known_giant(name, url)
        if is_giant:
            return False, giant_reason
        for kw in UNICORN_KEYWORDS:
            if kw in text_blob:
                return False, f"Excluded unicorn/enterprise signal: '{kw}'"

    # 3. Team-size limit (mostly startups, but also catches big creator media networks)
    explicit_size = lead.get("team_size_estimate")
    team_size: Optional[int] = None
    if isinstance(explicit_size, (int, float)) and explicit_size > 0:
        team_size = int(explicit_size)
    else:
        team_size = estimate_team_size_from_text(text_blob)
        if team_size is not None:
            lead["team_size_estimate"] = team_size

    if team_size is not None and team_size > rules.max_team_size:
        return False, f"Team size exceeds limit ({team_size:,} > {rules.max_team_size:,})"

    # 4. In-house copywriter / large marketing team exclusion
    if rules.exclude_inhouse_copywriters:
        for kw in INHOUSE_COPYWRITER_KEYWORDS:
            if kw in text_blob:
                return False, f"Excluded in-house copy/marketing signal: '{kw}'"

    return True, "Approved"


# ---------------------------------------------------------------------------
# Deterministic email validation (regex + DNS MX + optional API verifier)
# ---------------------------------------------------------------------------

EMAIL_REGEX = re.compile(
    r"^[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,24}$"
)

DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "tempmail.com", "10minutemail.com",
    "throwawaymail.com", "yopmail.com", "sharklasers.com", "trashmail.com",
    "getnada.com", "fakeinbox.com", "example.com", "example.org", "test.com",
}

ROLE_LOCAL_PARTS = {
    "info", "support", "help", "sales", "admin", "noreply", "no-reply",
    "billing", "privacy", "legal", "abuse", "jobs", "careers", "office",
}

_MX_CACHE: dict[str, str] = {}


def _check_mx_record(domain: str) -> str:
    """Return 'mx', 'no_mx', 'nxdomain', or 'dns_error' using dnspython with caching."""
    domain = domain.lower().strip(".")
    if domain in _MX_CACHE:
        return _MX_CACHE[domain]

    resolver = dns.resolver.Resolver()
    resolver.timeout = 3.0
    resolver.lifetime = 4.0

    result = "dns_error"
    try:
        answers = resolver.resolve(domain, "MX")
        if answers and len(answers) > 0:
            # RFC 7505 null MX check (priority 0, exchange '.')
            has_real_mx = any(str(r.exchange).strip(".") != "" for r in answers)
            result = "mx" if has_real_mx else "no_mx"
        else:
            result = "no_mx"
    except dns.resolver.NXDOMAIN:
        result = "nxdomain"
    except dns.resolver.NoAnswer:
        # RFC 5321 fallback: check A record if no MX exists
        try:
            a_ans = resolver.resolve(domain, "A")
            result = "risky_a_only" if a_ans else "no_mx"
        except dns.resolver.NXDOMAIN:
            result = "nxdomain"
        except (dns.resolver.NoAnswer, dns.exception.DNSException):
            result = "no_mx"
    except (dns.resolver.NoNameservers, dns.exception.Timeout, dns.exception.DNSException):
        result = "dns_error"

    _MX_CACHE[domain] = result
    return result


def _verify_via_api(
    email: str,
    api_key: str,
    provider: str = "Auto",
) -> Optional[str]:
    """Call optional ZeroBounce or Hunter email verifier API. Returns status or None on fallback."""
    key = (api_key or "").strip()
    if not key:
        return None

    chosen = provider.strip().lower()
    if chosen == "auto":
        # ZeroBounce keys are typically 32-char hex; Hunter keys are 40-char hex
        if len(key) >= 38:
            chosen = "hunter"
        else:
            chosen = "zerobounce"

    try:
        if chosen == "zerobounce":
            resp = requests.get(
                "https://api.zerobounce.net/v2/validate",
                params={"api_key": key, "email": email},
                timeout=10,
            )
            if resp.status_code == 200:
                status = str(resp.json().get("status", "")).lower()
                if status == "valid":
                    return "Valid"
                if status in {"invalid", "spamtrap", "abuse", "do_not_mail"}:
                    return "Invalid"
                if status in {"catch-all", "unknown"}:
                    return "Risky"
        elif chosen == "hunter":
            resp = requests.get(
                "https://api.hunter.io/v2/email-verifier",
                params={"email": email, "api_key": key},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json().get("data", {})
                status = str(data.get("status", "")).lower()
                if status in {"valid", "deliverable"}:
                    return "Valid"
                if status in {"invalid", "disposable"}:
                    return "Invalid"
                if status in {"accept_all", "webmail", "unknown", "risky"}:
                    return "Risky"
    except Exception:
        return None

    return None


def verify_email(
    email: str,
    verifier_api_key: str = "",
    verifier_provider: str = "Auto",
) -> str:
    """Validate an email deterministically via syntax + MX lookup (or optional verifier API).

    Status values:
    - 'Unverified': No public email found
    - 'Valid': Confirmed deliverable by optional Email Verifier API
    - 'MX Valid': Syntax valid and domain has active MX records
    - 'Risky': Role-based inbox, A-record-only domain, catch-all/unknown, or transient DNS error
    - 'Invalid': Bad syntax, disposable/placeholder domain, NXDOMAIN, or no MX record
    """
    cleaned = (email or "").strip().lower()
    if not cleaned or cleaned.startswith("not found"):
        return "Unverified"

    # Strip accidental mailto: prefix
    if cleaned.startswith("mailto:"):
        cleaned = cleaned[7:].strip()

    if not EMAIL_REGEX.match(cleaned):
        return "Invalid"

    local_part, domain = cleaned.rsplit("@", 1)
    if domain in DISPOSABLE_DOMAINS or domain.endswith((".example", ".invalid", ".local")):
        return "Invalid"

    # Try optional third-party API verifier first if keyed
    if verifier_api_key and verifier_api_key.strip():
        api_status = _verify_via_api(cleaned, verifier_api_key, verifier_provider)
        if api_status:
            return api_status

    mx_state = _check_mx_record(domain)
    if mx_state in {"nxdomain", "no_mx"}:
        return "Invalid"
    if mx_state in {"risky_a_only", "dns_error"}:
        return "Risky"
    if local_part in ROLE_LOCAL_PARTS or is_support_style_email(cleaned):
        return "Risky"
    return "MX Valid"


# ---------------------------------------------------------------------------
# Brand-domain relevance verification (prevents name collisions like David bar
# matching a musician's site davidofficial.net)
# ---------------------------------------------------------------------------

_NICHE_SYNONYMS: dict[str, set[str]] = {
    "health": {"health", "wellness", "nutrition", "supplement", "supplements", "vitamin", "protein", "fitness", "gut", "sleep", "longevity", "biohacking", "care", "medical", "clinic", "therapy", "mental", "healthy", "hydration", "electrolyte", "organic"},
    "wellness": {"wellness", "health", "fitness", "mindfulness", "nutrition", "supplement", "recovery", "sleep", "holistic", "protein", "hydration", "skincare", "self-care", "therapy", "gut", "energy"},
    "fitness": {"fitness", "workout", "gym", "training", "protein", "athletic", "run", "running", "recovery", "sport", "sports", "strength", "mobility", "coaching", "nutrition"},
    "sports": {"sport", "sports", "athlete", "athletic", "fitness", "training", "running", "marathon", "tennis", "soccer", "football", "basketball", "golf", "cycling", "recovery", "workout", "gear", "apparel", "team"},
    "nutrition": {"nutrition", "protein", "bar", "bars", "food", "snack", "snacks", "diet", "macro", "macros", "calorie", "calories", "supplement", "gut", "drink", "electrolyte", "meal", "health", "wellness"},
    "food": {"food", "snack", "bar", "drink", "beverage", "recipe", "kitchen", "coffee", "tea", "organic", "nutrition", "protein", "flavor", "shop", "ingredients"},
    "saas": {"software", "saas", "platform", "api", "workflow", "automation", "dashboard", "analytics", "cloud", "team", "enterprise", "app", "integrations", "pricing", "demo"},
    "ai": {"ai", "artificial", "intelligence", "model", "agent", "automation", "llm", "machine", "learning", "copilot", "platform", "software", "api"},
    "beauty": {"beauty", "skincare", "skin", "cosmetics", "makeup", "hair", "serum", "cream", "glow", "clean", "dermatologist", "spf", "routine"},
    "skincare": {"skincare", "skin", "beauty", "serum", "cleanser", "moisturizer", "spf", "dermatology", "glow", "routine", "ingredients"},
    "fintech": {"fintech", "finance", "financial", "banking", "payments", "credit", "investing", "wallet", "treasury", "accounting", "tax", "payroll"},
    "coffee": {"coffee", "espresso", "roast", "roaster", "beans", "brew", "cafe", "matcha", "drink", "subscription"},
    "ecommerce": {"shop", "store", "cart", "product", "brand", "shipping", "order", "bundle", "dtc", "ecommerce"},
}

_MUSIC_ENTERTAINMENT_MARKERS = (
    "discography", "new album", "debut album", "tour dates", "concert tickets",
    "official music video", "listen on spotify", "stream on apple music",
    "grammy", "record label", "songwriter", "rapper", "pop star", "dj set",
    "bandcamp", "soundcloud", "vinyl", "lyrics", "music artist",
)

_RELEVANCE_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "our", "are",
    "was", "were", "has", "have", "raised", "seed", "series", "round", "funding",
    "million", "startup", "company", "brand", "new", "launch", "launched", "news",
    "2024", "2025", "2026", "about", "into", "over", "more", "than", "their",
    "they", "them", "will", "been", "also", "just", "first", "latest", "announced",
}


def is_page_relevant_to_niche(
    title: str,
    body_text: str,
    niche: str,
    recent_news: str = "",
    lead_name: str = "",
) -> tuple[bool, str]:
    """Verify a fetched page actually belongs to the target niche/product, not a name collision.

    Returns (is_relevant, reason).
    """
    combined = f"{title or ''} {body_text or ''}".lower()
    if len(combined.strip()) < 40:
        # Too little text (JS shell / minimal HTML) to confidently reject
        return True, "Insufficient text to reject"

    niche_low = (niche or "").lower()
    niche_words = [w for w in re.findall(r"[a-z]{3,}", niche_low) if w not in _RELEVANCE_STOPWORDS]

    # Fast-reject obvious musician/artist sites when niche isn't music/entertainment
    is_music_niche = any(k in niche_low for k in ("music", "artist", "entertainment", "audio", "podcast", "concert"))
    if not is_music_niche:
        music_hits = sum(1 for m in _MUSIC_ENTERTAINMENT_MARKERS if m in combined)
        if music_hits >= 2:
            return False, "Resolved website appears to be a music/entertainment site, not the target startup"

    expected_keywords: set[str] = set(niche_words)
    for w in niche_words:
        if w in _NICHE_SYNONYMS:
            expected_keywords.update(_NICHE_SYNONYMS[w])

    # Include concrete product/context words from recent_news (e.g., 'protein', 'bar', 'peptide')
    for w in re.findall(r"[a-z]{4,}", (recent_news or "").lower()):
        if w not in _RELEVANCE_STOPWORDS:
            expected_keywords.add(w)

    if not expected_keywords:
        return True, "No niche keywords to check"

    hits = sum(1 for kw in expected_keywords if re.search(rf"\b{re.escape(kw)}\b", combined))
    if hits >= 1:
        return True, "Matched niche/product context"

    # If the page has substantial prose (>=250 chars) and ZERO overlap with niche or news, reject mismatch
    if len(combined) >= 250:
        return False, f"Page content does not relate to '{niche}'"

    return True, "Short page allowed"

_INLINE_EMAIL_RE = re.compile(
    r"\b([A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,24})\b"
)

_IGNORED_EMAIL_TOKENS = (
    "sentry", "wixpress", "cloudflare", "example.com", "example.org", "domain.com",
    "yourdomain", "email.com", "noreply", "no-reply", "donotreply", "do-not-reply",
    "schema.org", "googletagmanager", "googleapis", "amplitude", "segment.io",
    "hubspot", "intercom", "zendesk", "u003e", "u002f", "bootstrap", "jquery",
    "wght@", "react@", "webpack", "fontawesome", "placeholder", "name@company",
    "user@example", "test@", "sample@",
)

_IGNORED_EMAIL_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp",
    ".css", ".js", ".mjs", ".json", ".xml", ".woff", ".woff2", ".ttf",
    ".mp4", ".mp3", ".avif", ".pdf",
)


# Legal/compliance/automated/generic-support email prefixes blocked from outreach
BLOCKED_EMAIL_PREFIXES = {
    "privacy", "dpo", "legal", "security", "noreply", "no-reply", "donotreply",
    "do-not-reply", "abuse", "dmca", "gdpr", "compliance", "infosec",
    "trustandsafety", "accessibility", "copyright", "terms", "billing",
    "invoices", "receipts", "unsubscribe", "bounce", "postmaster",
    "mailer-daemon", "webmaster", "jobs", "careers", "recruiting", "hr",
    "talent", "investor", "investors", "ethics", "whistleblower",
    "support", "care", "customercare", "customerservice", "help", "helpdesk",
    "service", "orders", "returns", "shipping",
}

# Outreach-friendly prefixes prioritized above generic addresses
OUTREACH_PREFERRED_PREFIXES = {
    "hello", "hi", "hey", "team", "founder", "founders", "marketing",
    "partnerships", "partner", "collab", "collabs", "collaborations",
    "sponsorship", "sponsorships", "biz", "business", "brand", "brands",
    "media", "pr", "press", "growth", "outreach", "contact", "info",
}

PERSONAL_CREATOR_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "outlook.com",
    "hotmail.com", "icloud.com", "me.com", "proton.me", "protonmail.com",
}


_SUPPORT_STYLE_SUBSTRINGS = ("spprt", "support", "care", "scheduling", "help")


def is_support_style_email(email: str) -> bool:
    """Return True if an email's local part contains support-style tokens
    ('spprt', 'support', 'care', 'scheduling', 'help')."""
    cleaned = (email or "").strip().lower()
    if "@" not in cleaned:
        return False
    local = cleaned.split("@", 1)[0]
    return any(tok in local for tok in _SUPPORT_STYLE_SUBSTRINGS)


def is_blocked_outreach_email(email: str) -> bool:
    """Return True if an email uses a hard-blocked compliance, legal, security, or automated prefix.

    Note: support-style Gmails/emails containing 'spprt', 'support', 'care', 'scheduling',
    or 'help' are handled via heavy deprioritization in extract_all_public_emails() and
    marked 'Risky' in verify_email() if no better outreach email exists.
    """
    cleaned = (email or "").strip().lower()
    if "@" not in cleaned:
        return False
    local, domain = cleaned.split("@", 1)
    if local in BLOCKED_EMAIL_PREFIXES:
        # Keep personal-domain support-style Gmails as last-resort fallback (penalized & labeled Risky)
        if domain in PERSONAL_CREATOR_DOMAINS and is_support_style_email(cleaned):
            return False
        return True
    base_tok = re.split(r"[._+\-]", local, maxsplit=1)[0]
    return base_tok in {
        "privacy", "dpo", "legal", "security", "noreply", "abuse", "dmca",
        "gdpr", "donotreply", "customercare", "helpdesk",
    }


def extract_all_public_emails(
    text: str,
    preferred_domain: str = "",
    founder_name: str = "",
    is_creator: bool = False,
) -> list[str]:
    """Return deduplicated, outreach-ranked public emails found in text.

    Strictly skips legal/compliance/automated prefixes (privacy@, dpo@, legal@,
    security@, noreply@, no-reply@, abuse@, dmca@) and image/tracker junk.
    Prioritizes founder's first name, hello@, hi@, team@, founder@, marketing@,
    partnerships@, collab@, info@, and personal @gmail.com for creators.
    """
    if not text:
        return []
    pref = normalize_domain(preferred_domain) if preferred_domain else ""
    founder_first = ""
    if founder_name:
        f_tokens = re.findall(r"[a-z]+", founder_name.strip().lower())
        if f_tokens and len(f_tokens[0]) >= 3:
            founder_first = f_tokens[0]

    scored: dict[str, int] = {}
    for match in _INLINE_EMAIL_RE.findall(text):
        em = match.lower().strip(".,;:()[]{}<>\"'")
        if any(tok in em for tok in _IGNORED_EMAIL_TOKENS):
            continue
        if em.endswith(_IGNORED_EMAIL_EXTENSIONS):
            continue
        if not EMAIL_REGEX.match(em):
            continue
        local, domain = em.split("@", 1)
        if domain in DISPOSABLE_DOMAINS:
            continue
        if is_blocked_outreach_email(em):
            continue
        # Filter long hex tracker local parts (e.g., Sentry DSNs)
        if len(local) >= 24 and re.fullmatch(r"[0-9a-f]+", local):
            continue

        score = 0
        on_pref = bool(pref and (domain == pref or domain.endswith("." + pref)))
        if on_pref:
            score += 6

        if is_support_style_email(em):
            # Keep only as last-resort fallback if zero other outreach emails exist
            score = -20
        elif founder_first and (local == founder_first or local.startswith(founder_first + ".") or local.startswith(founder_first + "_")):
            score += 12
        elif local in {"hello", "hi", "hey", "founder", "founders", "marketing", "partnerships", "collab", "collabs", "collaborations"}:
            score += 8
        elif local in {"team", "contact", "sponsorship", "sponsorships", "biz", "business", "brand", "brands", "growth", "outreach", "press", "pr", "media"}:
            score += 6
        elif local == "info":
            score += 5
        elif is_creator and domain in PERSONAL_CREATOR_DOMAINS:
            score += 7
        elif local not in ROLE_LOCAL_PARTS:
            score += 4

        prev = scored.get(em)
        if prev is None or score > prev:
            scored[em] = score

    ordered = sorted(scored.items(), key=lambda pair: (-pair[1], pair[0]))
    non_support = [em for em, sc in ordered if sc > -20]
    if non_support:
        return non_support
    return [em for em, _ in ordered]


def extract_public_email(
    text: str,
    preferred_domain: str = "",
    founder_name: str = "",
    is_creator: bool = False,
) -> str:
    """Pull the best outreach-friendly public email from text without calling an LLM."""
    emails = extract_all_public_emails(
        text,
        preferred_domain=preferred_domain,
        founder_name=founder_name,
        is_creator=is_creator,
    )
    return emails[0] if emails else ""
