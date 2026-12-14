"""Convert research/paper/PAPER_v1.md (the single source of the paper) into latex/body.tex.

Handles the Markdown subset the paper uses: front matter, ## / ### headings, paragraphs with a bold lead-in,
bullet and numbered lists (one level), pipe tables with an italic "*Table N. ...*" caption above and optional
"*Notes.* ..." below, images with "Fig. N." captions, inline bold/italic/code, author-year citations, and the
unicode symbols in the text. Rerun after any edit to PAPER_v1.md:  python md2tex.py
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "PAPER_v1.md"
OUT = HERE / "body.tex"

# ---------------------------------------------------------------- citations
CITE = {("Cruz", "2025"): "cruz2025", ("Gurnee", "2024"): "gurnee2024", ("Jenner", "2024"): "jenner2024",
        ("Jiao", "2026"): "jiao2026", ("Karvonen", "2024"): "karvonen2024", ("Lad", "2025"): "lad2025",
        ("Lin", "2026"): "lin2026", ("Litman", "2026"): "litman2026", ("McGrath", "2022"): "mcgrath2022",
        ("McIlroy-Young", "2020"): "mcilroyyoung2020", ("Monroe", "2024"): "monroe2024",
        ("Poupart", "2024"): "poupart2024", ("Ruoss", "2024"): "ruoss2024", ("Sandmann", "2025"): "sandmann2025",
        ("McDougall", "2023"): "mcdougall2023", ("Stolfo", "2024"): "stolfo2024"}
NAME = r"([A-Z][\w-]+)(?: et al\.| & [A-Z]\w+)?"


def cites(s):
    s = re.sub(r"\(see also " + NAME + r", (\d{4})\)", lambda m: f"\\citep[see also][]{{{CITE[m[1], m[2]]}}}", s)
    s = re.sub(r"\(" + NAME + r", (\d{4})\)", lambda m: f"\\citep{{{CITE[m[1], m[2]]}}}", s)
    s = re.sub(NAME + r" \((\d{4})\)", lambda m: f"\\citet{{{CITE[m[1], m[2]]}}}", s)
    return s


# ---------------------------------------------------------------- math snippets (applied to raw text first)
MATH = [
    ("log p(move | brake off) − log p(move | brake on)",
     r"$\log p(\text{move}\mid\text{brake off}) - \log p(\text{move}\mid\text{brake on})$"),
    ("log p(solution | brake off) − log p(solution | brake on)",
     r"$\log p(\text{solution}\mid\text{brake off}) - \log p(\text{solution}\mid\text{brake on})$"),
    ("q_after(m) = W − L", r"$q_{\text{after}}(m) = W - L$"),
    ("q(m) = −q_after(m)", r"$q(m) = -q_{\text{after}}(m)$"),
    ("−q(m) = q_after(m)", r"$-q(m) = q_{\text{after}}(m)$"),
    ("q(V) − q(P) > 0.05", r"$q(V) - q(P) > 0.05$"),
    ("q = W − L", r"$q = W - L$"),
    ("log P_Maia-1500(solution)", r"$\log P_{\text{Maia-1500}}(\text{solution})$"),
    ("logit(T) − logit(Q)", r"$\mathrm{logit}(T) - \mathrm{logit}(Q)$"),
    ("Δ(logit T − logit Q)", r"$\Delta(\mathrm{logit}\,T - \mathrm{logit}\,Q)$"),
    ("ΔR²", r"$\Delta R^2$"), ("R²", r"$R^2$"),
    ("p ≥ 5%", r"$p \geq 5\%$"), ("p ≥ 2%", r"$p \geq 2\%$"),
]
SUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")


def math_first(s):
    for a, b in MATH:
        s = s.replace(a, b)
    # 5×10⁻³¹, 1.7×10⁻³
    s = re.sub(r"(\d+(?:\.\d+)?)×10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: f"${m[1]}\\times10^{{{m[2].translate(SUP)}}}$", s)
    return s


# ---------------------------------------------------------------- inline formatting outside $...$
UNI = {"−": "$-$", "–": "--", "→": r"$\rightarrow$", "×": r"$\times$", "Δ": r"$\Delta$", "≥": r"$\geq$",
       "≤": r"$\leq$", "≈": r"$\approx$", "ρ": r"$\rho$", "±": r"$\pm$", "…": r"\ldots{}", "š": r"\v{s}", "é": r"\'e"}


def esc_text(t):
    t = t.replace("\\", r"\textbackslash{}")
    for c in "%&#_":
        t = t.replace(c, "\\" + c)
    for k, v in UNI.items():
        t = t.replace(k, v)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    return t


def code(c, path=False):
    if path:
        return r"\path{" + c + "}"
    c = c.replace("\\", r"\textbackslash{}")
    for ch in "%&#_$":
        c = c.replace(ch, "\\" + ch)
    return r"\texttt{" + c.replace("…", r"\ldots{}") + "}"


def refs(s):
    """Section / Appendix / Table / Figure cross-references in already-escaped text."""
    s = re.sub(r"Sections (\d+) and (\d+)", r"Sections~\\ref{sec:\1} and~\\ref{sec:\2}", s)
    s = re.sub(r"Sections (\d+), (\d+) and (\d+)", r"Sections~\\ref{sec:\1}, \\ref{sec:\2} and~\\ref{sec:\3}", s)
    s = re.sub(r"Sections (\d+)--(\d+)", r"Sections~\\ref{sec:\1}--\\ref{sec:\2}", s)
    s = re.sub(r"(?<!their )Section (\d+)(?![.]\d)", r"Section~\\ref{sec:\1}", s)
    s = re.sub(r"Appendix ([A-E])\b", r"Appendix~\\ref{app:\1}", s)
    s = re.sub(r"Tables (\d+)--(\d+)", r"Tables~\\ref{tab:\1}--\\ref{tab:\2}", s)
    s = re.sub(r"Table (A?\d+)", r"Table~\\ref{tab:\1}", s)
    s = re.sub(r"Figs?\. (\d+)", r"Figure~\\ref{fig:\1}", s)
    return s


def inline(s, path_code=False, xref=True):
    s = cites(math_first(s))
    parts = re.split(r"(\$[^$]*\$|`[^`]*`|\\cite\w*(?:\[[^]]*\])*\{[^}]*\})", s)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("$") or p.startswith("\\cite"):
            out.append(p)
        elif p.startswith("`"):
            out.append(code(p[1:-1], path_code))
        else:
            t = esc_text(p)
            t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
            t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", t)
            out.append(refs(t) if xref else t)
    return "".join(out)


# ---------------------------------------------------------------- blocks
def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


# Per-table layouts for tables whose cells must not wrap (local to each table; tmlr.sty is untouched).
# num -> (size, \tabcolsep, column spec). Data columns are plain 'c', so no estimate or CI breaks across lines.
RL = ">{\\raggedright\\arraybackslash}"
LAYOUT = {
    "1": ("\\footnotesize", "1.5pt", "@{}" + RL + "p{3.0cm}" + "c" * 6 + "@{}"),
    "2": ("\\footnotesize", "3pt", "@{}" + RL + "p{2.0cm}" + (">{\\centering\\arraybackslash}p{2.3cm}") * 4 + "@{}"),
    "4": ("\\footnotesize", "2pt", "@{}l" + "c" * 6 + "@{}"),
    "6": ("\\footnotesize", "5pt", "@{}l" + "c" * 5 + "@{}"),
    "7": ("\\footnotesize", "6pt", "@{}lcccc@{}"),
    "9": ("\\footnotesize", "3.5pt", "@{}l" + "c" * 7 + "@{}"),
}

BROADER_IMPACT = r"""\iftmlr
\subsubsection*{Broader Impact Statement}
This work analyses open-source chess networks and public game and puzzle datasets to study how a network's internal
representations shape its move choices. We do not foresee negative societal impacts from it.
\fi
"""


def split_refs(body):
    """Table 6: the 'references: a / b / c' row becomes one row per reference network, after a rule."""
    out = []
    for r in body:
        if r[0].startswith("references: "):
            names = r[0][len("references: "):].split(" / ")
            cols = [c.split(" / ") if c else [""] * len(names) for c in r[1:]]
            assert all(len(c) == len(names) for c in cols), r
            out.append(None)  # \midrule marker
            for k, nm in enumerate(names):
                out.append(["ref: " + nm] + [c[k] for c in cols])
        else:
            out.append(r)
    return out


def table(caption, rows, notes, label, appendix):
    head, body = rows[0], rows[2:]
    n = len(head)
    num = label.split(":")[1]
    if num == "6":
        body = split_refs(body)

    def vis(c):  # visible length of a markdown cell
        return len(re.sub(r"[*`]", "", c))
    widths = [max(vis(r[k]) for r in [head] + body if r) for k in range(n)]
    o = ["\\begin{table}[htbp]", "\\centering"]
    if caption:
        o.append(f"\\caption{{{caption}}}\\label{{{label}}}")
    if appendix:  # Table A1: long file paths
        cell = lambda c: inline(c, path_code=True, xref=False)
        o += ["\\footnotesize", "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{2.7cm}"
              ">{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X@{}}"]
        end = ["\\end{tabularx}"]
    elif num in LAYOUT:
        size, sep, spec = LAYOUT[num]
        cell = lambda c: inline(c, xref=False).replace(" / ", "\\,/\\,")  # thin spaces keep a / b / c on one line
        o += [size, "\\setlength{\\tabcolsep}{%s}" % sep, "\\begin{tabular}{" + spec + "}"]
        end = ["\\end{tabular}"]
    elif sum(widths) + 3 * n <= 100:  # fits at \small
        cell = lambda c: inline(c, xref=False)
        o += ["\\small", "\\begin{tabular}{@{}l" + "c" * (n - 1) + "@{}}"]
        end = ["\\end{tabular}"]
    else:  # wrap: first column sized to its content (capped), the rest share the width
        cell = lambda c: inline(c, xref=False)
        w0 = min(widths[0], 30) * 0.6
        o += ["\\footnotesize", "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{%.1fem}" % w0
              + ">{\\centering\\arraybackslash}X" * (n - 1) + "@{}}"]
        end = ["\\end{tabularx}"]
    o.append("\\toprule")
    o.append(" & ".join(f"\\textbf{{{cell(h)}}}" if h else "" for h in head) + " \\\\")
    o.append("\\midrule")
    for r in body:
        o.append("\\midrule" if r is None else " & ".join(cell(c) for c in r) + " \\\\")
    o.append("\\bottomrule")
    o += end
    if notes:
        o.append("\\par\\smallskip\\begin{minipage}{\\textwidth}\\footnotesize " + inline(notes) + "\\end{minipage}")
    o.append("\\end{table}")
    return "\n".join(o)


FIGW = "0.92"  # figure width as a fraction of \\linewidth


def figure(alt, path):
    m = re.match(r"Fig\. (\d+)\. (.*)", alt, re.S)
    num, cap = m[1], m[2]
    return "\n".join(["\\begin{figure}[htbp]", "\\centering",
                      f"\\includegraphics[width={FIGW}\\linewidth]{{{Path(path).name}}}",
                      f"\\caption{{{inline(cap, xref=False)}}}\\label{{fig:{num}}}", "\\end{figure}"])


def main():
    lines = SRC.read_text().splitlines()
    i = 0
    if lines[0] == "---":                       # front matter
        i = lines.index("---", 1) + 1
    out, appendix, in_abstract, in_refs = [], False, False, False
    para = []

    def flush():
        nonlocal para
        if para:
            t = " ".join(x.strip() for x in para)
            m = re.match(r"\*\*(.+?)\*\*\s*(.*)", t)
            if m and not in_abstract:
                out.append(f"\\paragraph{{{inline(m[1])}}} {inline(m[2])}")
            else:
                out.append(inline(t))
            out.append("")
            para = []

    pending_caption = None
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if in_refs:                              # references come from references.bib
            if s.startswith("## Appendix"):
                in_refs = False
            else:
                i += 1; continue
        if s.startswith("# ") or s.startswith("*Authors"):
            i += 1; continue
        if s == "---":
            flush()
            if in_abstract:
                out.append("\\end{abstract}\n"); in_abstract = False
            i += 1; continue
        if s.startswith("## "):
            flush()
            h = s[3:]
            if h == "Abstract":
                out.append("\\begin{abstract}"); in_abstract = True
            elif h == "References":
                out.append(BROADER_IMPACT)
                out.append("\\bibliography{references}\n\\bibliographystyle{tmlr}\n")
                in_refs = True
            elif h.startswith("Appendix"):
                if not appendix:
                    out.append("\\clearpage\n\\appendix\n\\renewcommand{\\thetable}{A\\arabic{table}}\\setcounter{table}{0}\n")
                    appendix = True
                m = re.match(r"Appendix ([A-E])\. (.*)", h)
                if m[1] == "E":  # keep Appendix D's figure inside Appendix D
                    out.append("\\FloatBarrier")
                out.append(f"\\section{{{inline(m[2])}}}\\label{{app:{m[1]}}}\n")
            else:
                m = re.match(r"(\d+)\. (.*)", h)
                out.append(f"\\section{{{inline(m[2])}}}\\label{{sec:{m[1]}}}\n")
            i += 1; continue
        if s.startswith("*Table "):              # caption, possibly over several lines, ends with '*'
            flush()
            cap = [s]
            while not cap[-1].endswith("*"):
                i += 1; cap.append(lines[i].strip())
            c = " ".join(cap)[1:-1]
            m = re.match(r"Table (A?\d+)\. (.*)", c, re.S)
            pending_caption = (m[1], inline(m[2], xref=True))
            i += 1; continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            notes = None
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Notes.*"):
                nl = []
                while j < len(lines) and lines[j].strip():
                    nl.append(lines[j].strip()); j += 1
                notes = " ".join(nl); i = j
            num, cap = pending_caption if pending_caption else (None, None)
            out.append(table(cap, rows, notes, f"tab:{num}", appendix))
            out.append("")
            pending_caption = None
            continue
        if s.startswith("!["):
            flush()
            m = re.match(r"!\[(.*)\]\((.*)\)", s)
            out.append(figure(m[1], m[2])); out.append("")
            i += 1; continue
        lm = re.match(r"(- |\d+\. )(.*)", s)
        if lm and not ln.startswith(" "):
            flush()
            env = "itemize" if lm[1] == "- " else "enumerate"
            items = []
            while i < len(lines):
                l2 = lines[i]
                m2 = re.match(r"(- |\d+\. )(.*)", l2)
                if m2 and not l2.startswith(" "):
                    items.append([m2[2]])
                elif l2.startswith("  ") and l2.strip() and items:
                    items[-1].append(l2.strip())
                else:
                    break
                i += 1
            out.append(f"\\begin{{{env}}}")
            for it in items:
                out.append("\\item " + inline(" ".join(it)))
            out.append(f"\\end{{{env}}}\n")
            continue
        if not s:
            flush(); i += 1; continue
        para.append(ln); i += 1
    flush()
    body = "\n".join(out)
    # double-blind: \repolink is "supplementary material" in the TMLR build, "repository" in the arXiv build
    n_repo = body.count("the accompanying repository")
    assert n_repo == 2, n_repo
    body = body.replace("the accompanying repository", "the accompanying \\repolink{}")
    OUT.write_text("% Generated by md2tex.py from PAPER_v1.md. Do not edit by hand.\n\n" + body + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
