import re
from urllib.parse import urljoin, quote_plus
 
import requests
import feedparser
from bs4 import BeautifulSoup
from mcp.server.fastmcp import FastMCP
 
mcp = FastMCP("startup-research-mcp")
 
HEADERS = {"User-Agent": "startup-research-mcp/0.3"}
TIMEOUT = 10
 
 
# ---------------------------------------------------------------------------
# Tool: search_company
# Heuristic stub for now. Swap in a real lookup (Crunchbase/Clearbit/etc.)
@mcp.tool()
def search_company(name: str) -> dict:
    """Resolve a company name into a canonical record (guessed domain, guessed
    GitHub org). Call this first so other tools have consistent inputs to work with.
 
    Args:
        name: Company name as typed by the user, e.g. "Cursor AI"
    """
    slug = re.sub(r"\s+(ai|inc|labs|technologies)\.?$", "", name.strip().lower())
    slug = re.sub(r"\s+", "-", slug.strip())
 
    return {
        "query": name,
        "guessed_slug": slug,
        "guessed_domain": f"{slug}.com",
        "guessed_github_org": slug,
        "note": "Heuristic guess - verify before trusting downstream results.",
    }
 

# Tool: github_stats

@mcp.tool()
def github_stats(org: str) -> dict:
    """Fetch public GitHub stats for an organization or user: top repos,
    stars, forks, and primary languages.
 
    Args:
        org: GitHub org or username, e.g. "openai"
    """
    try:
        profile_resp = requests.get(
            f"https://api.github.com/orgs/{org}", headers=HEADERS, timeout=TIMEOUT
        )
        if profile_resp.status_code == 404:
            profile_resp = requests.get(
                f"https://api.github.com/users/{org}", headers=HEADERS, timeout=TIMEOUT
            )
        profile_resp.raise_for_status()
        profile = profile_resp.json()
 
        repos_resp = requests.get(
            f"https://api.github.com/users/{org}/repos",
            params={"per_page": 100, "sort": "updated"},
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        repos_resp.raise_for_status()
        repos = repos_resp.json()
    except requests.RequestException as e:
        return {"org": org, "error": str(e)}
 
    top_repos = sorted(repos, key=lambda r: r.get("stargazers_count", 0), reverse=True)[:5]
    top_repos = [
        {
            "name": r["name"],
            "stars": r["stargazers_count"],
            "forks": r["forks_count"],
            "language": r["language"],
            "url": r["html_url"],
        }
        for r in top_repos
    ]
 
    language_counts: dict[str, int] = {}
    for r in repos:
        lang = r.get("language")
        if lang:
            language_counts[lang] = language_counts.get(lang, 0) + 1
    top_languages = [
        {"language": lang, "repo_count": count}
        for lang, count in sorted(language_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]
 
    return {
        "org": org,
        "public_repos": profile.get("public_repos", len(repos)),
        "followers": profile.get("followers"),
        "blog": profile.get("blog") or None,
        "top_repos": top_repos,
        "top_languages": top_languages,
    }
  Tool: latest_news
# ---------------------------------------------------------------------------
@mcp.tool()
def latest_news(company: str, limit: int = 5) -> dict:
    """Fetch recent news headlines for a company via Google News RSS.
 
    Args:
        company: Company name to search for, e.g. "Cursor AI"
        limit: Max number of headlines to return (default 5)
    """
    feed_url = f"https://news.google.com/rss/search?q={quote_plus(company)}"
    parsed = feedparser.parse(feed_url)
 
    articles = []
    for entry in parsed.entries[:limit]:
        source = entry.get("source")
        articles.append(
            {
                "headline": entry.get("title"),
                "date": entry.get("published"),
                "link": entry.get("link"),
                "source": source.get("title") if isinstance(source, dict) else None,
            }
        )
 
    return {"company": company, "article_count": len(articles), "articles": articles}
 
 
# ---------------------------------------------------------------------------
# Tool: website_summary
# ---------------------------------------------------------------------------
@mcp.tool()
def website_summary(url: str) -> dict:
    """Fetch a company website and extract title, meta description, and key
    nav links (About / Careers / Pricing / Product).
 
    Args:
        url: Full URL of the company site, e.g. "https://cursor.com"
    """
    if not url.startswith("http"):
        url = f"https://{url}"
 
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as e:
        return {"url": url, "error": str(e)}
 
    soup = BeautifulSoup(resp.text, "html.parser")
 
    title = soup.title.string.strip() if soup.title and soup.title.string else None
 
    meta_desc = None
    tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if tag and tag.get("content"):
        meta_desc = tag["content"].strip()
 
    keywords = ("about", "career", "job", "pricing", "product", "customer")
    key_links = {}
    for a in soup.find_all("a", href=True):
        text = (a.get_text() or "").strip().lower()
        href = a["href"].lower()
        for kw in keywords:
            if kw in text or kw in href:
                key_links.setdefault(kw, urljoin(url, a["href"]))
 
    return {
        "url": url,
        "title": title,
        "meta_description": meta_desc,
        "key_links": key_links,
    }
 
 
# ---------------------------------------------------------------------------
# Tool: tech_stack_detection
# ---------------------------------------------------------------------------
SIGNATURES = {
    "React": [r"react-dom", r"data-reactroot", r"__REACT"],
    "Next.js": [r"__NEXT_DATA__", r"/_next/static"],
    "Vue.js": [r"data-v-app", r"__VUE__"],
    "Tailwind CSS": [r"tailwindcss", r"class=\"[^\"]*\b(flex|grid)-[a-z]+\b"],
    "WordPress": [r"wp-content", r"wp-includes"],
    "Webflow": [r"webflow\.js", r"data-wf-site"],
    "Vercel": [r"vercel\.app", r"x-vercel-id"],
    "Cloudflare": [r"cloudflare", r"cf-ray"],
    "Google Analytics": [r"gtag\(", r"googletagmanager\.com"],
    "Shopify": [r"cdn\.shopify\.com", r"Shopify\.theme"],
}
 
 
@mcp.tool()
def tech_stack_detection(url: str) -> dict:
    """Detect common frontend/hosting technologies used by a company website
    via lightweight signature matching on page source and response headers.
 
    Args:
        url: Full URL of the company site, e.g. "https://cursor.com"
    """
    if not url.startswith("http"):
        url = f"https://{url}"
 
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as e:
        return {"url": url, "error": str(e)}
 
    haystack = resp.text + " " + " ".join(f"{k}:{v}" for k, v in resp.headers.items())
 
    detected = [
        tech
        for tech, patterns in SIGNATURES.items()
        if any(re.search(p, haystack, re.IGNORECASE) for p in patterns)
    ]
 
    return {"url": url, "detected_technologies": detected}
 
 

# Boot

if __name__ == "__main__":
    mcp.run(transport="stdio")
 
