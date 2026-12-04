"""Public webpage fetcher and deterministic contact/signal extractor."""

from __future__ import annotations

import ipaddress
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from crewai.tools import tool

from agents.serach_agent.config import BLOCKED_SCRAPE_DOMAINS, MARKETPLACE_DOMAINS
from pipeline.config import PIPELINE_HTTP_CONCURRENCY
from pipeline.http_pool import get_shared_http_pool

_EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_IGNORED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")
_IGNORED_EMAIL_PREFIXES = ("noreply@", "no-reply@", "donotreply@", "do-not-reply@", "mailer-daemon@")
_IGNORED_EMAIL_DOMAINS = ("example.com", "example.org", "sentry.io", "wixpress.com", "schema.org")

_REPOST_PHRASES = (
    "reposted",
    "still hiring",
    "multiple openings",
    "multiple positions",
    "urgently hiring",
    "growing team",
)


def _matches_domain(hostname: str, domains: tuple[str, ...]) -> bool:
    """Return True if hostname equals or is a subdomain of any domain in domains."""
    host = hostname.lower().rstrip(".")
    return any(host == d or host.endswith(f".{d}") for d in domains)


def is_blocked_domain(url: str) -> bool:
    """Return True if the URL belongs to a login-walled or restricted site."""
    host = urlparse(url).hostname or ""
    return _matches_domain(host, BLOCKED_SCRAPE_DOMAINS)


def is_marketplace_domain(url: str) -> bool:
    """Return True if the URL belongs to an excluded freelancer marketplace."""
    host = urlparse(url).hostname or ""
    return _matches_domain(host, MARKETPLACE_DOMAINS)


def is_private_or_local_url(url: str) -> bool:
    """Return True if URL is non-HTTP(S) or points to localhost/private IP space."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return True

    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return True

    try:
        ip_obj = ipaddress.ip_address(host)
        return (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
        )
    except ValueError:
        # Hostname is a domain name, not a literal IP address
        return False


def detect_work_type_hint(text: str) -> str:
    """Detect whether the text mentions remote, hybrid, or on-site work."""
    lowered = (text or "").lower()
    if any(term in lowered for term in ("remote", "work from home", "wfh", "telecommute")):
        return "remote"
    if "hybrid" in lowered:
        return "hybrid"
    if any(term in lowered for term in ("on-site", "onsite", "in-office", "in office", "work from office")):
        return "onsite"
    return "unknown"


def detect_repost_hint(text: str) -> bool:
    """Return True if text contains explicit repost or multiple-openings signals."""
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in _REPOST_PHRASES)


def _is_valid_public_email(email: str) -> bool:
    """Filter out noreply addresses, placeholder domains, and asset filenames."""
    lowered = (email or "").strip().lower()
    if not lowered or lowered.endswith(_IGNORED_EXTENSIONS):
        return False
    if lowered.startswith(_IGNORED_EMAIL_PREFIXES):
        return False
    domain = lowered.split("@", 1)[-1]
    if any(domain == d or domain.endswith(f".{d}") for d in _IGNORED_EMAIL_DOMAINS):
        return False
    return True


def _find_job_posting_nodes(data: Any) -> list[dict[str, Any]]:
    """Recursively collect JSON-LD dicts whose @type includes JobPosting."""
    found: list[dict[str, Any]] = []
    if isinstance(data, list):
        for item in data:
            found.extend(_find_job_posting_nodes(item))
    elif isinstance(data, dict):
        raw_type = data.get("@type")
        types = [raw_type] if isinstance(raw_type, str) else (raw_type if isinstance(raw_type, list) else [])
        if any(str(t).lower() == "jobposting" for t in types):
            found.append(data)
        if isinstance(data.get("@graph"), list):
            found.extend(_find_job_posting_nodes(data["@graph"]))
    return found


def extract_job_posting_jsonld(soup: BeautifulSoup) -> dict[str, Any]:
    """Extract structured JobPosting fields from <script type='application/ld+json'> tags."""
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw_text = script.string or script.get_text() or ""
        if not raw_text.strip():
            continue
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        nodes = _find_job_posting_nodes(parsed)
        if not nodes:
            continue
        node = nodes[0]
        org = node.get("hiringOrganization") if isinstance(node.get("hiringOrganization"), dict) else {}
        loc = node.get("jobLocation")
        if isinstance(loc, list) and loc:
            loc = loc[0]
        country = ""
        if isinstance(loc, dict):
            addr = loc.get("address")
            if isinstance(addr, dict):
                country = str(addr.get("addressCountry") or "").strip()
        job_loc_type = str(node.get("jobLocationType") or "").upper()
        work_type = "remote" if "TELECOMMUTE" in job_loc_type else ""
        return {
            "title": str(node.get("title") or "").strip(),
            "company_name": str(org.get("name") or "").strip(),
            "company_website": str(org.get("sameAs") or org.get("url") or "").strip(),
            "country": country,
            "work_type": work_type,
            "date_posted": str(node.get("datePosted") or "").strip(),
        }
    return {}


def extract_public_page_info(html: str, url: str) -> dict[str, Any]:
    """Parse HTML and extract verified public contacts, text excerpt, and scoring hints."""
    soup = BeautifulSoup(html or "", "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    # Extract structured JobPosting JSON-LD before decomposing <script> tags
    job_posting = extract_job_posting_jsonld(soup)

    # Collect mailto links, tel links, and public social links before stripping tags
    emails: list[str] = []
    phones: list[str] = []
    linkedin_url = ""
    instagram_url = ""

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        lowered_href = href.lower()

        if lowered_href.startswith("mailto:"):
            addr = href.split(":", 1)[1].split("?")[0].strip()
            if _is_valid_public_email(addr) and addr not in emails:
                emails.append(addr)
        elif lowered_href.startswith("tel:"):
            phone = href.split(":", 1)[1].split("?")[0].strip()
            if phone and phone not in phones:
                phones.append(phone)
        elif "linkedin.com/" in lowered_href and not linkedin_url:
            linkedin_url = href
        elif "instagram.com/" in lowered_href and not instagram_url:
            instagram_url = href

    # Remove non-content tags before extracting readable body text
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    clean_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()

    # Also find plain-text emails in the visible text
    for match in _EMAIL_REGEX.findall(clean_text):
        if _is_valid_public_email(match) and match not in emails:
            emails.append(match)

    work_hint = job_posting.get("work_type") or detect_work_type_hint(f"{title} {clean_text}")

    return {
        "url": url,
        "title": title,
        "emails": ", ".join(emails[:3]),
        "phones": ", ".join(phones[:3]),
        "linkedin": linkedin_url,
        "instagram": instagram_url,
        "work_type_hint": work_hint,
        "repost_hint": detect_repost_hint(f"{title} {clean_text}"),
        "is_marketplace": is_marketplace_domain(url),
        "job_posting": job_posting,
        "text_excerpt": clean_text[:3000],
    }


def fetch_public_page_raw(url: str, use_cache: bool = True) -> dict[str, Any]:
    """Safely fetch a public webpage via shared pool and return extracted evidence."""
    cleaned_url = (url or "").strip()
    if is_private_or_local_url(cleaned_url):
        return {"url": cleaned_url, "error": "Blocked non-public or invalid URL."}
    if is_blocked_domain(cleaned_url):
        return {"url": cleaned_url, "error": "Skipped login-walled or restricted domain."}

    pool = get_shared_http_pool()
    if use_cache:
        cached = pool.get_cached(cleaned_url)
        if cached is not None:
            return cached

    try:
        response = pool.get(cleaned_url)
        final_url = str(response.url)

        # Re-verify final URL after redirects
        if is_private_or_local_url(final_url) or is_blocked_domain(final_url):
            result = {"url": final_url, "error": "Redirected to blocked or non-public URL."}
        elif response.status_code >= 400:
            result = {"url": final_url, "error": f"HTTP {response.status_code} fetching page."}
        else:
            result = extract_public_page_info(response.text, final_url)
    except Exception as exc:
        result = {"url": cleaned_url, "error": f"Failed to fetch page: {exc}"}

    if use_cache:
        pool.set_cached(cleaned_url, result)
    return result


@tool("Fetch public webpage")
def fetch_public_page(url: str) -> str:
    """Fetch a public job post or company page to verify company info, contacts, and signals."""
    info = fetch_public_page_raw(url)
    return json.dumps(info, ensure_ascii=False)


def prefetch_hits(
    hits: list[dict[str, str]],
    max_pages: int = 35,
    fetcher=fetch_public_page_raw,
    max_workers: int = PIPELINE_HTTP_CONCURRENCY,
) -> list[dict[str, Any]]:
    """Enrich search hits concurrently with public webpage data before handing to the LLM.

    Skips blocked/private URLs automatically and caps live HTTP fetches to max_pages.
    """
    results: list[dict[str, Any]] = [{} for _ in hits]
    to_fetch: list[tuple[int, str]] = []

    for idx, hit in enumerate(hits):
        url = str(hit.get("url") or "").strip()
        page_info: dict[str, Any] = {}
        if url and is_blocked_domain(url):
            page_info = {"url": url, "skipped": "login-walled domain"}
        elif url and len(to_fetch) < max_pages and not is_private_or_local_url(url):
            to_fetch.append((idx, url))

        results[idx] = {
            "query": hit.get("query", ""),
            "title": hit.get("title", ""),
            "url": url,
            "snippet": hit.get("snippet", ""),
            "page_info": page_info,
        }

    if to_fetch:
        workers = max(1, min(max_workers, len(to_fetch)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_idx = {executor.submit(fetcher, url): idx for idx, url in to_fetch}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx]["page_info"] = future.result()
                except Exception as exc:
                    results[idx]["page_info"] = {"url": results[idx]["url"], "error": str(exc)}

    return results


def format_prefetched_context(enriched_hits: list[dict[str, Any]]) -> str:
    """Format search hits and fetched webpage evidence into a compact prompt block."""
    blocks: list[str] = []
    for idx, item in enumerate(enriched_hits, start=1):
        info = item.get("page_info") or {}
        excerpt = str(info.get("text_excerpt") or "")[:1200]
        jp = info.get("job_posting") or {}
        jp_line = ""
        if jp:
            jp_line = (
                f"- Structured JobPosting: title={jp.get('title', '')} | "
                f"org={jp.get('company_name', '')} | website={jp.get('company_website', '')} | "
                f"country={jp.get('country', '')} | work_type={jp.get('work_type', '')}\n"
            )
        block = (
            f"### Candidate Hit #{idx}\n"
            f"- Query: {item.get('query', '')}\n"
            f"- Title: {item.get('title', '')}\n"
            f"- URL: {item.get('url', '')}\n"
            f"- Snippet: {item.get('snippet', '')}\n"
            f"- Page Title: {info.get('title', '')}\n"
            f"{jp_line}"
            f"- Public Emails: {info.get('emails', '')}\n"
            f"- Public Phones: {info.get('phones', '')}\n"
            f"- Public LinkedIn: {info.get('linkedin', '')}\n"
            f"- Public Instagram: {info.get('instagram', '')}\n"
            f"- Work Type Hint: {info.get('work_type_hint', 'unknown')}\n"
            f"- Repost/Multi-Opening Hint: {info.get('repost_hint', False)}\n"
            f"- Fetch Note/Error: {info.get('error') or info.get('skipped') or 'ok'}\n"
            f"- Page Excerpt: {excerpt}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)

