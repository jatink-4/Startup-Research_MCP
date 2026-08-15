# Startup Research MCP

An MCP (Model Context Protocol) server that acts like an AI startup analyst. Instead of manually checking GitHub, Google News, and a company's website every time you want to research a startup, this server exposes that as a set of tools an AI can call directly.



## Why this exists

Most portfolio MCP projects wrap a single API. This one aggregates data from multiple sources (GitHub, news, live websites) behind a set of small, focused tools, which is closer to how a real research workflow works — and closer to how MCP is meant to be used.

## Tools

| Tool | What it does | Data source |
|---|---|---|
| `search_company` | Normalizes a company name into a guessed slug, domain, and GitHub org | Heuristic (no API) |
| `github_stats` | Top repos, stars, forks, and top languages for a GitHub org/user | GitHub public REST API |
| `latest_news` | Recent headlines for a company | Google News RSS |
| `website_summary` | Page title, meta description, and key nav links (About/Careers/Pricing) | Live site scrape |
| `tech_stack_detection` | Detects frameworks/hosting (React, Next.js, Tailwind, Vercel, Cloudflare, etc.) | Signature matching on page source + headers |

All tools return plain Python dictionaries (JSON-serializable) so any AI client can read the results directly.

## Project structure

```
startup-research-mcp-python/
├── server.py          # the MCP server and all five tools
└── requirements.txt   # dependencies
```


## Requirements

- Python 3.10+
- Internet access (tools call live APIs and websites)

## Setup

```bash
git clone <your-repo-url>
cd startup-research-mcp-python
pip install -r requirements.txt
```

## Running the server

```bash
python server.py
```

The server communicates over **stdio** (standard input/output), which is the standard way lightweight MCP servers talk to clients.

## Connecting it to an AI client

Most MCP-compatible clients (e.g. Claude Desktop) let you register a server by pointing at the command that runs it. Example config entry:

```json
{
  "mcpServers": {
    "startup-research": {
      "command": "python",
      "args": ["/absolute/path/to/server.py"]
    }
  }
}
```

Once connected, the client will see all five tools and can call them automatically based on what you ask.

## Example

**Prompt:** "Research Cursor AI"

**What happens behind the scenes:**
1. `search_company("Cursor AI")` → guesses domain and GitHub org
2. `github_stats("cursor")` → real stars, forks, top languages
3. `website_summary("cursor.com")` → title, description, key links
4. `tech_stack_detection("cursor.com")` → detected frameworks
5. `latest_news("Cursor AI")` → recent headlines

The AI combines all five results into a single readable report.

- **Each tool does one job.** Instead of one giant "research this company" function, the work is split into small, independently useful tools. This is the pattern MCP is designed around, and it makes each tool easier to test, reuse, or swap out later.



## Tech stack

- Python 3
- [`mcp`](https://pypi.org/project/mcp/) (FastMCP) — MCP server framework
- `requests` — HTTP calls
- `beautifulsoup4` — HTML parsing
- `feedparser` — RSS parsing

## License

MIT (or your preference — update this section before publishing).
