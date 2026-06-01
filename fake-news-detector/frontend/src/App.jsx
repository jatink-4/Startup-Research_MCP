import { useState, useRef, useEffect } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:5000";

const SAMPLE_TEXTS = [
  {
    label: "Try a fake headline",
    text: "SHOCKING: Government EXPOSED in massive cover-up!! Scientists they don't want you to know discovered a MIRACLE cure — mainstream media is HIDING this BOMBSHELL from the public!!!",
  },
  {
    label: "Try a real headline",
    text: "Researchers at Stanford University published findings in Nature showing a 12% reduction in carbon emissions from urban areas that adopted electric public transit systems over the past decade.",
  },
];

function ConfidenceBar({ prob_fake, prob_real }) {
  return (
    <div className="conf-bar-wrap">
      <div className="conf-label">
        <span>REAL</span><span>FAKE</span>
      </div>
      <div className="conf-track">
        <div className="conf-real" style={{ width: `${prob_real * 100}%` }} />
        <div className="conf-fake" style={{ width: `${prob_fake * 100}%` }} />
      </div>
      <div className="conf-pct">
        <span>{(prob_real * 100).toFixed(1)}%</span>
        <span>{(prob_fake * 100).toFixed(1)}%</span>
      </div>
    </div>
  );
}

function TokenHighlight({ tokens }) {
  if (!tokens?.length) return null;
  return (
    <div className="token-wrap">
      {tokens.map((t, i) => {
        const intensity = Math.min(Math.abs(t.score), 1);
        const suspicious = t.is_suspicious;
        return (
          <span
            key={i}
            className={`token ${suspicious ? "token-sus" : ""}`}
            style={{ "--intensity": intensity }}
            title={`SHAP score: ${t.score.toFixed(3)}`}
          >
            {t.token}{" "}
          </span>
        );
      })}
    </div>
  );
}

function RedFlags({ flags }) {
  if (!flags?.length) return null;
  return (
    <div className="red-flags">
      <div className="red-flags-title">⚑ Linguistic Red Flags</div>
      <div className="flags-list">
        {flags.map((f, i) => <span key={i} className="flag-pill">{f}</span>)}
      </div>
    </div>
  );
}

export default function App() {
  const [text, setText]       = useState("");
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState("");
  const [health, setHealth]   = useState(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then(r => r.json())
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  async function handleAnalyze() {
    if (!text.trim()) return;
    setLoading(true); setError(""); setResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, explain: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Server error");
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const isFake = result?.label === "FAKE";

  return (
    <div className="app">
      {/* ── Scanlines overlay ── */}
      <div className="scanlines" />

      {/* ── Header ── */}
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-icon">◈</span>
            <div className="logo-text">
              <span className="logo-main">VERIDECT</span>
              <span className="logo-sub">AI Fake News Analyzer</span>
            </div>
          </div>
          <div className="status-pill">
            <span className={`status-dot ${health ? "online" : "offline"}`} />
            {health ? `Model: ${health.model || "loaded"}` : "API offline"}
          </div>
        </div>
      </header>

      <main className="main">
        {/* ── Hero ── */}
        <section className="hero">
          <h1 className="hero-title">
            <span className="hero-line1">DETECT</span>
            <span className="hero-line2">MISINFORMATION</span>
            <span className="hero-line3">IN SECONDS</span>
          </h1>
          <p className="hero-sub">
            DistilBERT transformer trained on LIAR · ISOT · Kaggle benchmark datasets.
            SHAP explainability surfaces exactly which tokens drove the verdict.
          </p>
        </section>

        {/* ── Input card ── */}
        <section className="input-card">
          <div className="input-label">Paste article text or headline</div>
          <textarea
            ref={textareaRef}
            className="textarea"
            value={text}
            onChange={e => setText(e.target.value)}
            placeholder="Enter news text here…"
            rows={6}
          />

          <div className="input-footer">
            <div className="sample-btns">
              {SAMPLE_TEXTS.map(s => (
                <button key={s.label} className="sample-btn"
                  onClick={() => { setText(s.text); setResult(null); }}>
                  {s.label}
                </button>
              ))}
            </div>
            <div className="char-count">{text.length} / 10 000</div>
          </div>

          <button
            className={`analyze-btn ${loading ? "loading" : ""}`}
            onClick={handleAnalyze}
            disabled={loading || !text.trim()}
          >
            {loading
              ? <><span className="spinner" />Analyzing…</>
              : "▶  Analyze Article"
            }
          </button>

          {error && <div className="error-box">⚠ {error}</div>}
        </section>

        {/* ── Result card ── */}
        {result && (
          <section className={`result-card ${isFake ? "result-fake" : "result-real"}`}>
            <div className="verdict-row">
              <div className={`verdict-badge ${isFake ? "badge-fake" : "badge-real"}`}>
                <span className="badge-icon">{isFake ? "✕" : "✓"}</span>
                <span className="badge-label">{result.label}</span>
              </div>
              <div className="verdict-meta">
                <div className="conf-number">
                  {(result.confidence * 100).toFixed(1)}% confidence
                </div>
                <div className="inference-time">{result.inference_ms}ms inference</div>
              </div>
            </div>

            <ConfidenceBar prob_fake={result.prob_fake} prob_real={result.prob_real} />

            {/* SHAP token highlights */}
            {result.explanation?.highlighted_tokens?.length > 0 && (
              <div className="explain-section">
                <div className="section-title">
                  Token Attribution
                  <span className="method-badge">{result.explanation.method}</span>
                </div>
                <TokenHighlight tokens={result.explanation.highlighted_tokens} />
                <div className="legend">
                  <span className="legend-sus">■</span> suspicious weight
                  <span className="legend-norm" style={{marginLeft:"1rem"}}>■</span> neutral
                </div>
              </div>
            )}

            {/* Red flags */}
            <RedFlags flags={result.linguistic_red_flags} />

            {/* Top suspicious phrases */}
            {result.explanation?.top_suspicious_phrases?.length > 0 && (
              <div className="phrases-section">
                <div className="section-title">Top Suspicious Tokens</div>
                <div className="phrases-list">
                  {result.explanation.top_suspicious_phrases.map((p, i) => (
                    <span key={i} className="phrase-tag">#{p}</span>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      {/* ── Footer ── */}
      <footer className="footer">
        <span>VERIDECT · DistilBERT NLP · SHAP Explainability</span>
        <span>Built for AI/ML Portfolio · {new Date().getFullYear()}</span>
      </footer>

      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        :root {
          --bg:       #080a0f;
          --surface:  #0e1117;
          --border:   #1e2535;
          --accent:   #00e5ff;
          --danger:   #ff2d55;
          --success:  #00ff87;
          --text:     #e8eaf0;
          --muted:    #5a6070;
          --fake-glow: 0 0 40px rgba(255,45,85,0.25);
          --real-glow: 0 0 40px rgba(0,255,135,0.15);
        }

        html { font-size: 16px; }
        body { background: var(--bg); color: var(--text); font-family: 'Syne', sans-serif; min-height: 100vh; }

        .scanlines {
          position: fixed; inset: 0; pointer-events: none; z-index: 999;
          background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px);
        }

        /* ── Header ── */
        .header { border-bottom: 1px solid var(--border); background: rgba(8,10,15,0.95); position: sticky; top: 0; z-index: 100; backdrop-filter: blur(10px); }
        .header-inner { max-width: 900px; margin: 0 auto; padding: 1rem 1.5rem; display: flex; align-items: center; justify-content: space-between; }
        .logo { display: flex; align-items: center; gap: .75rem; }
        .logo-icon { font-size: 1.6rem; color: var(--accent); }
        .logo-main { display: block; font-family: 'Space Mono', monospace; font-weight: 700; font-size: 1.1rem; letter-spacing: .15em; color: var(--accent); }
        .logo-sub  { display: block; font-size: .7rem; letter-spacing: .1em; color: var(--muted); text-transform: uppercase; }
        .status-pill { font-family: 'Space Mono', monospace; font-size: .7rem; display: flex; align-items: center; gap: .4rem; border: 1px solid var(--border); border-radius: 2rem; padding: .3rem .75rem; color: var(--muted); }
        .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
        .status-dot.online { background: var(--success); box-shadow: 0 0 6px var(--success); }
        .status-dot.offline { background: var(--danger); }

        /* ── Main layout ── */
        .main { max-width: 900px; margin: 0 auto; padding: 3rem 1.5rem 4rem; }

        /* ── Hero ── */
        .hero { margin-bottom: 3rem; }
        .hero-title { line-height: 1; margin-bottom: 1.25rem; }
        .hero-line1 { display: block; font-size: clamp(2.5rem, 8vw, 5rem); font-weight: 800; color: var(--text); letter-spacing: -.02em; }
        .hero-line2 { display: block; font-size: clamp(2.5rem, 8vw, 5rem); font-weight: 800; letter-spacing: -.02em;
          background: linear-gradient(90deg, var(--danger), var(--accent));
          -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .hero-line3 { display: block; font-size: clamp(1rem, 3vw, 1.4rem); font-weight: 400; color: var(--muted); letter-spacing: .3em; margin-top: .4rem; }
        .hero-sub { color: var(--muted); font-size: .9rem; max-width: 500px; line-height: 1.7; font-family: 'Space Mono', monospace; }

        /* ── Input card ── */
        .input-card { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 1.75rem; margin-bottom: 1.5rem; }
        .input-label { font-size: .7rem; letter-spacing: .15em; text-transform: uppercase; color: var(--muted); margin-bottom: .75rem; font-family: 'Space Mono', monospace; }
        .textarea { width: 100%; background: var(--bg); border: 1px solid var(--border); border-radius: 3px; padding: 1rem; color: var(--text); font-family: 'Space Mono', monospace; font-size: .85rem; line-height: 1.7; resize: vertical; outline: none; transition: border-color .2s; }
        .textarea:focus { border-color: var(--accent); }
        .textarea::placeholder { color: var(--muted); }

        .input-footer { display: flex; align-items: center; justify-content: space-between; margin-top: .75rem; flex-wrap: wrap; gap: .5rem; }
        .sample-btns { display: flex; gap: .5rem; flex-wrap: wrap; }
        .sample-btn { background: transparent; border: 1px solid var(--border); color: var(--muted); font-family: 'Space Mono', monospace; font-size: .7rem; padding: .35rem .75rem; border-radius: 2px; cursor: pointer; transition: all .15s; }
        .sample-btn:hover { border-color: var(--accent); color: var(--accent); }
        .char-count { font-family: 'Space Mono', monospace; font-size: .7rem; color: var(--muted); }

        .analyze-btn { width: 100%; margin-top: 1.25rem; padding: 1rem; background: var(--accent); color: var(--bg); font-family: 'Space Mono', monospace; font-weight: 700; font-size: .9rem; letter-spacing: .1em; border: none; border-radius: 3px; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: .5rem; transition: all .2s; }
        .analyze-btn:hover:not(:disabled) { background: #40eeff; transform: translateY(-1px); }
        .analyze-btn:disabled { opacity: .5; cursor: not-allowed; transform: none; }
        .analyze-btn.loading { background: var(--border); color: var(--muted); }

        .spinner { width: 14px; height: 14px; border: 2px solid currentColor; border-top-color: transparent; border-radius: 50%; animation: spin .7s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }

        .error-box { margin-top: 1rem; padding: .75rem 1rem; background: rgba(255,45,85,.1); border: 1px solid var(--danger); border-radius: 3px; color: var(--danger); font-family: 'Space Mono', monospace; font-size: .8rem; }

        /* ── Result card ── */
        .result-card { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 2rem; animation: fadeUp .4s ease; }
        .result-fake { border-color: rgba(255,45,85,.4); box-shadow: var(--fake-glow); }
        .result-real { border-color: rgba(0,255,135,.3); box-shadow: var(--real-glow); }
        @keyframes fadeUp { from { opacity:0; transform: translateY(16px); } to { opacity:1; transform: none; } }

        .verdict-row { display: flex; align-items: center; gap: 1.5rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
        .verdict-badge { display: flex; align-items: center; gap: .6rem; }
        .badge-icon { width: 44px; height: 44px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; font-weight: 700; }
        .badge-fake .badge-icon { background: rgba(255,45,85,.15); color: var(--danger); border: 2px solid var(--danger); }
        .badge-real .badge-icon { background: rgba(0,255,135,.1); color: var(--success); border: 2px solid var(--success); }
        .badge-label { font-family: 'Space Mono', monospace; font-weight: 700; font-size: 1.6rem; letter-spacing: .1em; }
        .badge-fake .badge-label { color: var(--danger); }
        .badge-real .badge-label { color: var(--success); }
        .conf-number { font-family: 'Space Mono', monospace; font-size: .9rem; color: var(--text); }
        .inference-time { font-family: 'Space Mono', monospace; font-size: .7rem; color: var(--muted); }

        /* confidence bar */
        .conf-bar-wrap { margin-bottom: 1.5rem; }
        .conf-label { display: flex; justify-content: space-between; font-family: 'Space Mono', monospace; font-size: .7rem; color: var(--muted); margin-bottom: .3rem; letter-spacing: .1em; }
        .conf-track { display: flex; height: 8px; border-radius: 4px; overflow: hidden; background: var(--border); }
        .conf-real { background: var(--success); transition: width .6s cubic-bezier(.4,0,.2,1); }
        .conf-fake { background: var(--danger); transition: width .6s cubic-bezier(.4,0,.2,1); }
        .conf-pct  { display: flex; justify-content: space-between; font-family: 'Space Mono', monospace; font-size: .7rem; color: var(--muted); margin-top: .3rem; }

        /* explain section */
        .explain-section, .phrases-section { margin-bottom: 1.5rem; }
        .section-title { font-size: .7rem; letter-spacing: .15em; text-transform: uppercase; color: var(--muted); margin-bottom: .75rem; font-family: 'Space Mono', monospace; display: flex; align-items: center; gap: .5rem; }
        .method-badge { background: var(--border); color: var(--muted); font-size: .6rem; padding: .15rem .4rem; border-radius: 2px; }

        .token-wrap { line-height: 2.2; }
        .token { border-radius: 2px; padding: .1rem .15rem; transition: background .2s; }
        .token-sus { background: rgba(255, 45, 85, calc(0.15 + var(--intensity, 0) * 0.45)); color: #ffa0b4; font-weight: 600; }

        .legend { font-family: 'Space Mono', monospace; font-size: .65rem; color: var(--muted); margin-top: .5rem; }
        .legend-sus { color: var(--danger); }
        .legend-norm { color: var(--border); }

        /* red flags */
        .red-flags { margin-bottom: 1.5rem; }
        .red-flags-title { font-size: .7rem; letter-spacing: .15em; text-transform: uppercase; color: var(--danger); margin-bottom: .5rem; font-family: 'Space Mono', monospace; }
        .flags-list { display: flex; flex-wrap: wrap; gap: .4rem; }
        .flag-pill { background: rgba(255,45,85,.12); border: 1px solid rgba(255,45,85,.3); color: var(--danger); font-family: 'Space Mono', monospace; font-size: .7rem; padding: .25rem .6rem; border-radius: 2px; }

        /* phrases */
        .phrases-list { display: flex; flex-wrap: wrap; gap: .4rem; }
        .phrase-tag { background: rgba(0,229,255,.08); border: 1px solid rgba(0,229,255,.2); color: var(--accent); font-family: 'Space Mono', monospace; font-size: .75rem; padding: .25rem .6rem; border-radius: 2px; }

        /* Footer */
        .footer { border-top: 1px solid var(--border); padding: 1.25rem 1.5rem; max-width: 900px; margin: 0 auto; display: flex; justify-content: space-between; font-family: 'Space Mono', monospace; font-size: .65rem; color: var(--muted); flex-wrap: wrap; gap: .5rem; }

        @media (max-width: 600px) {
          .hero-line1, .hero-line2 { font-size: 2.4rem; }
          .verdict-row { gap: 1rem; }
        }
      `}</style>
    </div>
  );
}
