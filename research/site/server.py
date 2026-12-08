"""Read-only browser for the Direction 1 experiments. Standard library only.

Reads RESULTS.md, the handover/morning notes, results/*.csv and logs on every request, so new
experiments appear as the agent appends them. No authentication.

    python3 server.py --port 8765
"""
import argparse
import csv
import html
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import content

SITE = Path(__file__).resolve().parent
RESEARCH = SITE.parent
D1 = RESEARCH / "d1"
RESULTS = D1 / "results"
LOGS = RESULTS / "logs"
FIGS = D1 / "report" / "figures"
VIZ = RESEARCH / "viz"

MIME = {".html": "text/html; charset=utf-8", ".json": "application/json", ".png": "image/png",
        ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml", ".csv": "text/csv"}


# ---------------------------------------------------------------- data

def experiments():
    """Split RESULTS.md into (num, title, date, markdown) sections."""
    text = (D1 / "RESULTS.md").read_text()
    parts = re.split(r"(?m)^## (?=Experiment )", text)
    out = []
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        m = re.match(r"Experiment (\d+)\s*[—–-]\s*(.*?)\s*(?:\((\d{4}-\d{2}-\d{2})\))?\s*$", head)
        if not m:
            continue
        out.append((int(m.group(1)), m.group(2), m.group(3) or "", body.strip()))
    return out


def newest_file(pattern):
    """Newest D1 file matching pattern (by experiment number in the name)."""
    fs = sorted(D1.glob(pattern), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)] or [0])
    return fs[-1] if fs else D1 / pattern.replace("*", "")


def safe_child(base, name):
    p = (base / unquote(name)).resolve()
    return p if p.is_file() and base.resolve() in p.parents else None


def running():
    try:
        ps = subprocess.run(["ps", "-eo", "pid,etime,args"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    return [l.strip() for l in ps.splitlines() if re.search(r"run_exp\d+\w*\.py", l) and "grep" not in l]


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or r.stderr.strip()
    except Exception as e:
        return f"unavailable ({e})"


def ago(ts):
    s = int(time.time() - ts)
    return f"{s}s ago" if s < 90 else f"{s // 60} min ago" if s < 5400 else f"{s // 3600} h ago" if s < 172800 else f"{s // 86400} d ago"


# ---------------------------------------------------------------- html

CSS = """
:root{--bg:#f6f5f1;--panel:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#dedcd5;--accent:#2f5fd0;
--good:#1d8a4e;--bad:#c4392f;--warm:#b86e0e;--new:#2f5fd0}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--panel:#1d1d1c;--ink:#ecebe6;--muted:#9c9a92;
--line:#33322f;--accent:#7aa2ff;--good:#4cc283;--bad:#ff7a6e;--warm:#f0a94a;--new:#7aa2ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
header{display:flex;gap:18px;align-items:center;flex-wrap:wrap;padding:12px 22px;border-bottom:1px solid var(--line);
position:sticky;top:0;background:var(--bg);z-index:5}
header .brand{font-weight:700;letter-spacing:.2px;color:var(--ink)}
header nav{display:flex;gap:14px;flex-wrap:wrap;font-size:14px}
header nav a{color:var(--muted)}header nav a.on{color:var(--ink);font-weight:600}
main{max-width:980px;margin:0 auto;padding:26px 22px 80px}
h1{font-size:26px;margin:0 0 6px;line-height:1.25}h2{font-size:19px;margin:34px 0 10px}h3{font-size:16px;margin:24px 0 8px}
.lede{font-size:17px;max-width:760px}
.muted{color:var(--muted)}.small{font-size:13px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(280px,1fr))}
.story .card h3{margin:0 0 6px;font-size:15px}.story .card p{margin:0;font-size:14px}
.step{font:600 12px ui-monospace,monospace;color:var(--muted)}
table{border-collapse:collapse;font-size:13.5px;margin:10px 0 16px;display:block;overflow-x:auto;max-width:100%}
th,td{padding:5px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;white-space:nowrap}
th{font-weight:600;background:var(--panel)}
td.num{text-align:right;font-variant-numeric:tabular-nums}
code,pre{font-family:ui-monospace,"JetBrains Mono","DejaVu Sans Mono",monospace;font-size:13px}
code{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:0 4px}
pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;white-space:pre-wrap}
pre code{border:0;padding:0}
.exp-list a.row{display:grid;grid-template-columns:52px 1fr;gap:12px;padding:12px 4px;border-bottom:1px solid var(--line);color:inherit}
.exp-list a.row:hover{background:var(--panel);text-decoration:none}
.exp-list .n{font:700 20px ui-monospace,monospace;color:var(--muted)}
.exp-list .t{font-weight:600}.exp-list .d{font-size:14px;color:var(--muted)}
.badge{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:99px;margin-left:6px;vertical-align:2px}
.badge.new{background:var(--new);color:var(--bg)}.badge.run{background:var(--warm);color:var(--bg)}
.takeaway{border-left:4px solid var(--accent);padding:10px 14px;background:var(--panel);border-radius:0 8px 8px 0;margin:14px 0 22px}
.md img{max-width:100%}
.md blockquote{border-left:3px solid var(--line);margin:0;padding-left:12px;color:var(--muted)}
.pager{display:flex;justify-content:space-between;margin-top:40px;font-size:14px}
dl.gloss{display:grid;grid-template-columns:150px 1fr;gap:6px 16px;margin:0}
dl.gloss dt{font-weight:600}dl.gloss dd{margin:0;color:var(--muted)}
.fig{margin:0 0 26px}.fig img{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:12px 0}
.flow .box{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:13px;max-width:210px}
.flow .box b{display:block}.flow .arr{color:var(--muted);font-size:18px}
.flow .good{border-color:var(--good)}.flow .bad{border-color:var(--bad)}
@media (max-width:640px){dl.gloss{grid-template-columns:1fr}.exp-list a.row{grid-template-columns:38px 1fr}}
"""

MD_JS = """
<script src="https://cdn.jsdelivr.net/npm/marked@12/marked.min.js"></script>
<script>
document.querySelectorAll('script[type="text/markdown"]').forEach(s=>{
  const div=document.createElement('div');div.className='md';
  if(window.marked){div.innerHTML=marked.parse(s.textContent);}
  else{const pre=document.createElement('pre');pre.textContent=s.textContent;div.appendChild(pre);}
  div.querySelectorAll('td').forEach(td=>{if(/^[\\s+\\u2212\\-]?[\\d.,]+%?\\s*$/.test(td.textContent))td.classList.add('num')});
  s.replaceWith(div);
});
</script>
"""


def md_block(text):
    # embed raw markdown safely; rendered client-side
    return '<script type="text/markdown">' + text.replace("</script", "<\\/script") + "</script>"


def page(title, body, active="", refresh=None):
    links = [("/", "Overview"), ("/experiments", "Experiments"), ("/status", "Live run"),
             ("/figures", "Figures"), ("/files", "Data"), ("/plan", "Plan"), ("/viz/", "Board viewer")]
    nav = "".join(f'<a href="{h}" class="{"on" if h == active else ""}">{t}</a>' for h, t in links)
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{meta}
<title>{html.escape(title)} · Latent Gambit</title><style>{CSS}</style></head><body>
<header><a class="brand" href="/">Latent Gambit · Direction 1</a><nav>{nav}</nav></header>
<main>{body}</main>{MD_JS}</body></html>"""


def run_badge(num):
    return any(re.search(rf"run_exp{num}(?!\d)", l) for l in running())


def overview():
    exps = experiments()
    done = len(exps)
    latest = exps[-1] if exps else None
    story = "".join(f'<div class="card"><div class="step">{i + 1}</div><h3>{t}</h3><p>{b}</p></div>'
                    for i, (t, b) in enumerate(content.STORY))
    gloss = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in content.GLOSSARY)
    procs = running()
    live = (f'<b>{len(procs)}</b> experiment script(s) running now. <a href="/status">See live run →</a>'
            if procs else 'No experiment script running right now. <a href="/status">Latest logs →</a>')
    morning = newest_file("MORNING_*.md")
    mlink = ' The agent\'s summary is ready: <a href="/morning">read it →</a>' if morning.exists() else ""
    flow = """
<div class="flow">
 <div class="box good"><b>Look-ahead</b>L12H12, L13H3 relay the follow-up (t3) into t1: "this move works"</div>
 <div class="arr">→</div>
 <div class="box"><b>Target square t1</b>the token where the decision is made</div>
 <div class="arr">←</div>
 <div class="box bad"><b>Brake (FFN14, 30 neurons)</b>"don't": lowers every move to t1, the tactical move most</div>
 <div class="arr">←</div>
 <div class="box"><b>Last-block heads L14H1, L14H3</b>bring in the enemy king and t1 itself; add extra brake in forgotten puzzles</div>
 <div class="arr">←</div>
 <div class="box bad"><b>Drivers (FFN13, ~10 neurons)</b>"heavy piece lands en prise": a sacrifice detector</div>
 <div class="arr">←</div>
 <div class="box"><b>FFN12 + encoder13 heads</b>target square content, moving piece, enemy king, t3</div>
</div>"""
    return page("Overview", f"""
<h1>Why does Leela forget the winning move?</h1>
{content.INTRO}
<p class="muted small">{done} experiments logged · latest: Exp {latest[0]} — {html.escape(latest[1])} · {live}{mlink}</p>
<h2>The story so far</h2>
<div class="grid story">{story}</div>
<h2>The circuit, in one picture</h2>
<p class="muted small">The two signals meet at the target square of the tactical move.
The decision depends on which one is stronger.</p>{flow}
<h2>Words used everywhere</h2>
<div class="card"><dl class="gloss">{gloss}</dl></div>
<p style="margin-top:28px"><a href="/experiments">Browse the experiments one by one →</a></p>
""", "/")


def exp_list():
    rows = []
    for num, title, date, _ in experiments():
        tk = content.TAKEAWAYS.get(num)
        badge = '<span class="badge new">new</span>' if not tk else ""
        if run_badge(num):
            badge += '<span class="badge run">running</span>'
        desc = tk or "Logged by the agent; summary not written yet. Open for the full section."
        rows.append(f'<a class="row" href="/exp/{num}"><div class="n">{num}</div><div>'
                    f'<div class="t">{html.escape(title)}{badge}</div><div class="d">{html.escape(desc)}</div>'
                    f'<div class="small muted">{date}</div></div></a>')
    return page("Experiments", f"""<h1>Experiments</h1>
<p class="muted">Each one has a one-line takeaway; click for the full log entry (tables, findings, caveats).
New entries from the running agent appear here automatically.</p>
<div class="exp-list">{''.join(rows)}</div>""", "/experiments")


def exp_page(num):
    exps = experiments()
    idx = next((i for i, e in enumerate(exps) if e[0] == num), None)
    if idx is None:
        return None
    n, title, date, body = exps[idx]
    tk = content.TAKEAWAYS.get(n)
    tk_html = (f'<div class="takeaway"><b>In one line:</b> {html.escape(tk)}</div>' if tk else
               '<div class="takeaway"><span class="badge new">new</span> Written by the agent; '
               'no plain-language summary yet.</div>')
    prev = f'<a href="/exp/{exps[idx - 1][0]}">← Exp {exps[idx - 1][0]}</a>' if idx > 0 else "<span></span>"
    nxt = f'<a href="/exp/{exps[idx + 1][0]}">Exp {exps[idx + 1][0]} →</a>' if idx + 1 < len(exps) else "<span></span>"
    files = sorted(p.name for p in RESULTS.glob(f"exp{n}[_a-z.]*") if p.suffix in (".csv", ".png", ".txt"))
    flinks = ("<h3>Data files</h3><p class='small'>" + " · ".join(
        f'<a href="/file/{f}">{f}</a>' for f in files) + "</p>") if files else ""
    return page(f"Exp {n}", f"""<p class="muted small"><a href="/experiments">Experiments</a> / {n}</p>
<h1>Experiment {n}: {html.escape(title)}</h1><p class="muted small">{date}</p>{tk_html}
{md_block(body)}{flinks}<div class="pager">{prev}{nxt}</div>""", "/experiments")


def status(selected=None):
    procs = running()
    logs = sorted(LOGS.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    sel = safe_child(LOGS, selected) if selected else (logs[0] if logs else None)
    plist = "".join(f"<li><code>{html.escape(l)}</code></li>" for l in procs) or "<li class='muted'>none</li>"
    loglinks = "".join(
        f'<tr><td><a href="/status?log={p.name}">{p.name}</a></td><td>{ago(p.stat().st_mtime)}</td>'
        f'<td class="num">{p.stat().st_size / 1024:.1f} KB</td></tr>' for p in logs[:25])
    tail = ""
    if sel:
        lines = sel.read_text(errors="replace").splitlines()[-80:]
        err = sel.with_suffix(".err")
        etail = ""
        if err.exists() and err.stat().st_size:
            el = [l for l in err.read_text(errors="replace").splitlines() if "Warning" not in l][-15:]
            if el:
                etail = f"<h3>{err.name} (last lines, warnings hidden)</h3><pre>{html.escape(chr(10).join(el))}</pre>"
        tail = f"<h3>{sel.name} · last 80 lines · {ago(sel.stat().st_mtime)}</h3><pre>{html.escape(chr(10).join(lines))}</pre>{etail}"
    return page("Live run", f"""<h1>Live run</h1>
<p class="muted small">Refreshes every 30 s. GPU: <code>{html.escape(gpu())}</code></p>
<h2>Running now</h2><ul>{plist}</ul>
{tail}
<h2>Recent logs</h2><table><tr><th>log</th><th>updated</th><th>size</th></tr>{loglinks}</table>
""", "/status", refresh=30)


def figures():
    caps = {"fig1": "Sublayer ablation (Exp 1)", "fig2": "Top-k neurons off (Exp 2)", "fig3": "Solve rate vs normal-play cost (Exp 3/4)",
            "fig4": "Policy vs value (Exp 5)", "fig5": "Where the brake fires (Exp 6)", "fig6": "Look-ahead and brake meet at t1 (Exp 7)", "exp1": "Solve rate vs normal-play cost, incl. FFN13 drivers (Exp 17)", "exp2": "Solve rate vs normal-play cost, incl. head levers (Exp 20)"}
    figs = sorted(FIGS.glob("*.png")) + sorted(RESULTS.glob("*.png"))
    items = "".join(
        f'<figure class="fig"><img src="/{"fig" if p.parent == FIGS else "file"}/{p.name}" loading="lazy">'
        f'<figcaption class="small muted">{caps.get(p.name[:4], p.name)}</figcaption></figure>' for p in figs)
    return page("Figures", f"<h1>Figures</h1><p class='muted'>From the internal report (Exps 1–7), plus any new figures the agent saves.</p>{items}", "/figures")


def files():
    rows = "".join(
        f'<tr><td><a href="/file/{p.name}">{p.name}</a></td><td>{ago(p.stat().st_mtime)}</td>'
        f'<td class="num">{p.stat().st_size / 1024:.0f} KB</td></tr>'
        for p in sorted(RESULTS.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True))
    return page("Data", f"<h1>Result tables</h1><p class='muted'>Every CSV the experiments wrote, newest first.</p><table><tr><th>file</th><th>updated</th><th>size</th></tr>{rows}</table>", "/files")


def csv_page(p, limit=1000):
    with p.open(newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return page(p.name, f"<h1>{p.name}</h1><p>empty</p>", "/files")
    head, body = rows[0], rows[1:]

    def cell(v):
        try:
            x = float(v)
            v = f"{x:.4g}" if abs(x) < 1e5 and x != int(x) else v
            return f'<td class="num">{html.escape(v)}</td>'
        except ValueError:
            return f"<td>{html.escape(v)}</td>"
    t = "<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(cell(v) for v in r) + "</tr>" for r in body[:limit])
    more = f"<p class='muted small'>Showing {limit} of {len(body)} rows.</p>" if len(body) > limit else ""
    return page(p.name, f"""<p class="muted small"><a href="/files">Data</a> / {p.name}</p><h1>{p.name}</h1>
<p class="small"><a href="/raw/{p.name}">download CSV</a> · {len(body)} rows</p>{more}<table>{t}</table>""", "/files")


def md_file_page(path, title, active):
    if not path.exists():
        return page(title, f"<h1>{title}</h1><p class='muted'>Not written yet.</p>", active)
    return page(title, md_block(path.read_text()), active)


# ---------------------------------------------------------------- server

class H(BaseHTTPRequestHandler):
    server_version = "lg-site"

    def log_message(self, fmt, *a):
        pass

    def send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        self.end_headers()
        self.wfile.write(data)

    def static(self, base, name):
        p = safe_child(base, name)
        if not p:
            return self.send(404, page("Not found", "<h1>Not found</h1>"))
        self.send(200, p.read_bytes(), MIME.get(p.suffix, "application/octet-stream"))

    def do_GET(self):
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)
        try:
            if path == "/":
                return self.send(200, overview())
            if path == "/experiments":
                return self.send(200, exp_list())
            m = re.fullmatch(r"/exp/(\d+)", path)
            if m:
                r = exp_page(int(m.group(1)))
                return self.send(200 if r else 404, r or page("Not found", "<h1>No such experiment</h1>"))
            if path == "/status":
                return self.send(200, status(q.get("log", [None])[0]))
            if path == "/figures":
                return self.send(200, figures())
            if path == "/files":
                return self.send(200, files())
            if path == "/plan":
                return self.send(200, md_file_page(newest_file("HANDOVER_*.md"), "Plan", "/plan"))
            if path == "/morning":
                return self.send(200, md_file_page(newest_file("MORNING_*.md"), "Agent summary", "/"))
            if path == "/report":
                return self.send(200, md_file_page(D1 / "REPORT_direction1.md", "Report (Exps 1–31)", "/"))
            if path.startswith("/fig/"):
                return self.static(FIGS, path[5:])
            if path.startswith("/raw/"):
                return self.static(RESULTS, path[5:])
            if path.startswith("/file/"):
                p = safe_child(RESULTS, path[6:])
                if p and p.suffix == ".csv":
                    return self.send(200, csv_page(p))
                if p and p.suffix == ".txt":
                    return self.send(200, page(p.name, f"<h1>{p.name}</h1><pre>{html.escape(p.read_text(errors='replace'))}</pre>", "/files"))
                return self.static(RESULTS, path[6:])
            if path == "/viz":
                self.send_response(301)
                self.send_header("Location", "/viz/")
                self.end_headers()
                return
            if path.startswith("/viz/"):
                return self.static(VIZ, path[5:] or "index.html")
            return self.send(404, page("Not found", "<h1>Not found</h1>"))
        except Exception as e:
            return self.send(500, page("Error", f"<h1>Error</h1><pre>{html.escape(repr(e))}</pre>"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"serving on http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
