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
 
