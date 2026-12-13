r"""
clean_for_embedding.py v2 - one text cleanup for every title and abstract before embedding.

The abstracts in papers_final.jsonl come from several sources (Semantic Scholar, conference lists,
OpenAlex, arXiv, Crossref, JMLR, CVF), each formatting text and math a bit differently. This module
turns all of them - and every query abstract in Task 2 - into the same plain-text form. It writes no
files: the cleaned texts are made from the data whenever they are needed (in about a minute), so they
always match it.

How to use it
  In your own code (Task 2):
      import sys; sys.path.insert(0, "/content/drive/MyDrive")   # the folder holding this file
      from clean_for_embedding import corpus_texts, outside_texts, embedding_text
      papers = corpus_texts()    # your papers, from s2_data/papers_final.jsonl
      outside = outside_texts()  # outside papers with a title or abstract, from s2_data/outside_papers.jsonl
      # embed the "text" of each; clean every query the same way before embedding it:
      query_text = embedding_text(title="", abstract=raw_query_abstract)
  To see how the cleaning comes out (counts and examples; nothing is written):
      !python clean_for_embedding.py

What it does (identical for corpus and queries)
  - decodes HTML entities; removes HTML/XML tags (incl. JATS and MathML), URLs (also inside \href and \url;
    \href{url}{text} keeps its text), Markdown markup, citation, colour and layout commands, a leading
    "Abstract:" label and trailing copyright lines
  - turns LaTeX into plain words: $\mathcal{O}(\sqrt{T})$ -> O(sqrt(T)), \alpha -> alpha, \le -> <=
  - writes the same symbols typed as Unicode the same way: α -> alpha, ≤ -> <=, ℓ -> l, √ -> sqrt
  - normalizes Unicode (ligatures, full-width characters), quotes, dashes and spacing
  - keeps upper/lower case and stop words: transformer models need natural sentences
    (for a TF-IDF baseline, let the vectorizer lowercase and drop stop words itself)
  - in the corpus, an abstract under 15 words (e.g. "N/A") counts as missing and the paper is represented
    by its title; an abstract over 500 words is cut to its first 500 (some sources append unrelated text).
    Queries are never dropped for being short.

Fields of each text (dicts in a list)
  corpus_texts():  paperId, conference, year, title, abstract, abstract_status (ok / trimmed / too_short /
                   missing), text
  outside_texts(): paperId, year, venue, cited_by_in_set, title, abstract, abstract_status, text
                   (outside papers with neither a title nor an abstract are left out)
  text = "<title>. <abstract>", or just the title when there is no usable abstract.
  For SPECTER / SPECTER2, build title + tokenizer.sep_token + abstract from the two fields instead.
"""
import html
import json
import os
import random
import re
import statistics
import unicodedata
from collections import Counter

MIN_WORDS, MAX_WORDS = 15, 500

GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
         "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"]
# LaTeX command -> plain word or symbol
LATEX = {name: name for name in GREEK}
LATEX.update({name.capitalize(): name.capitalize() for name in GREEK})
LATEX.update({"varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi", "varrho": "rho", "varsigma": "sigma",
              "varpi": "pi", "le": "<=", "leq": "<=", "ge": ">=", "geq": ">=", "neq": "!=", "ne": "!=",
              "approx": "approx", "sim": "sim", "infty": "infinity", "times": "x", "cdot": " ", "in": "in",
              "notin": "not in", "to": "->", "rightarrow": "->", "leftarrow": "<-", "Rightarrow": "=>",
              "mapsto": "->", "pm": "+/-", "ell": "l", "ldots": "...", "cdots": "...", "dots": "...",
              "forall": "for all", "exists": "exists", "subset": "subset", "subseteq": "subset", "cup": "union",
              "cap": "intersection", "langle": "(", "rangle": ")", "lvert": "|", "rvert": "|", "mid": "|",
              "int": "integral", "quad": " ", "qquad": " ", "left": " ", "right": " ", "big": " ", "Big": " ",
              "textemdash": " - ", "textendash": "-",
              # shorthands many papers define for themselves (\eg, \ie, \etal in the CVPR template)
              "ie": "i.e.", "eg": "e.g.", "etal": "et al.", "wrt": "w.r.t.", "iid": "i.i.d.", "cf": "cf.",
              "vs": "vs.", "etc": "etc."})
# style, size and layout commands used without braces ({\em word}, \mathcal O, \small) leave nothing behind
LATEX.update({name: "" for name in ("mathcal", "mathbb", "mathbf", "mathrm", "mathit", "mathsf", "mathtt", "mathfrak",
                                    "boldsymbol", "bm", "textbf", "textit", "textrm", "texttt", "textsf", "textsc",
                                    "emph", "operatorname", "displaystyle", "textstyle", "scriptstyle", "rm", "bf",
                                    "it", "cal", "sf", "tt", "limits", "nolimits", "em", "sl", "sc", "tiny",
                                    "scriptsize", "footnotesize", "small", "normalsize", "large", "Large", "LARGE",
                                    "huge", "Huge", "normalfont", "itshape", "bfseries", "scshape", "upshape",
                                    "rmfamily", "sffamily", "ttfamily", "noindent", "newline", "linebreak", "par",
                                    "centering", "smallskip", "medskip", "bigskip", "hfill", "vfill", "protect",
                                    "relax", "xspace", "footnotemark",
                                    # links and colours whose argument is broken in the source ('\url{https://...')
                                    "href", "url", "textcolor", "colorbox", "color")})
# the same symbols written in Unicode -> the same plain form
UNICODE = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon", "ζ": "zeta",
           "η": "eta", "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu",
           "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi",
           "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta",
           "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
           "≤": "<=", "≥": ">=", "≠": "!=", "≈": "approx", "∼": "sim", "∞": "infinity", "√": "sqrt", "×": "x",
           "·": " ", "∈": "in", "∉": "not in", "→": "->", "←": "<-", "⇒": "=>", "↦": "->", "±": "+/-",
           "∂": "partial", "∇": "nabla", "∑": "sum", "∏": "prod", "∫": "integral", "∀": "for all", "∃": "exists",
           "⊂": "subset", "⊆": "subset", "∪": "union", "∩": "intersection", "⟨": "(", "⟩": ")",
           "‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": " - ", "−": "-",
           "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
           "\u00ad": ""}
UNICODE_TABLE = {ord(k): f" {v} " if v.isalpha() and len(v) > 1 else v for k, v in UNICODE.items()}

TAG_NAMES = ("a|abbr|abstract|annotation|b|big|blockquote|bold|br|caption|center|cite|code|del|disp-formula|div|"
             "em|email|ext-link|fn|font|graphic|h[1-6]|hr|i|img|inline-formula|inline-graphic|ins|italic|kbd|label|"
             "li|list|list-item|mark|math|mfrac|mi|mn|mo|monospace|mrow|mspace|msqrt|msub|msubsup|msup|mtext|"
             "named-content|nobr|ol|p|pre|q|s|samp|sc|sec|semantics|small|span|strike|strong|styled-content|sub|"
             "sup|table|td|th|title|tr|tt|u|ul|underline|uri|var|wbr|xref")
# a real tag: a known name (or any prefix:name, as in jats:p or mml:mi) with well-formed attributes;
# 'a<b implies f(x) > g(y)' is not a tag
TAG = re.compile(r"</?(?:[A-Za-z][\w.-]*:[\w.-]+|(?:%s))(?:\s+[\w:.-]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'<>]+))?)*\s*/?>"
                 % TAG_NAMES, re.I)
STYLE = re.compile(r"\\(?:mathcal|mathbb|mathbf|mathrm|mathit|mathsf|mathtt|mathfrak|boldsymbol|bm|textbf|textit|"
                   r"textrm|texttt|textsf|textsc|text|emph|operatorname|mbox|hbox|underline|overline|hat|widehat|"
                   r"tilde|widetilde|bar|vec|dot|ddot)\s*\{([^{}]*)\}")
COPYRIGHT = re.compile(r"(?:©|\(c\)|\bcopyright\b)\s*(?:©\s*)?(?:19|20)\d{2}\b", re.I)


def tidy(text):
    """Single spaces, no space before closing punctuation or after opening brackets, no empty brackets."""
    text = re.sub(r"\(\s*\)|\[\s*\]", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"(?<=[\w)\]]) -(?=[A-Za-z])", "-", text)                   # '$k$-means' -> 'k-means', not 'k -means'
    return text.strip()


def clean_text(text):
    """Plain, consistent text from an abstract (or title) in any of the source formats.
    Cleaning already-clean text changes nothing, so queries can safely be cleaned more than once."""
    text = text or ""
    for _ in range(4):
        cleaned = _clean_once(text)
        if cleaned == text:
            break
        text = cleaned
    return text


def _clean_once(text):
    for _ in range(3):  # entities can be escaped twice (&amp;lt;)
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    # markup: titles inside abstracts, duplicated TeX inside MathML, then all remaining tags
    text = re.sub(r"<(?:jats:)?title[^>]*>.*?</(?:jats:)?title>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<(?:mml:)?annotation[^>]*>.*?</(?:mml:)?annotation>", " ", text, flags=re.S | re.I)
    text = TAG.sub(" ", text)
    # links and Markdown. LaTeX links and colours go first: the URL rule would also swallow '}{link text'
    arg = r"\{((?:[^{}]|\{[^{}]*\})*)\}"                                        # {...}, one level of nesting
    text = re.sub(r"\\(?:textcolor|colorbox)\s*\{[^{}]*\}\s*" + arg, r"\1", text)  # \textcolor{red}{x} -> x
    text = re.sub(r"\\(?:textcolor|colorbox|color)\s*\{[^{}]*\}", " ", text)     # \color{blue}, \textcolor{red}x
    text = re.sub(r"\\href\s*\{[^{}]*\}\s*" + arg, r" \1 ", text)               # \href{url}{text} -> text
    text = re.sub(r"\\url\s*\{([^{}]*)\}", r" \1 ", text)                     # then removed like any other URL
    text = re.sub(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)", r"\1", text)
    text = re.sub(r"(?:\s(?:at|from|via|on|here)\s*:?)?\s*(?:https?://|www\.)[^\s<>\"]*[^\s<>\".,;:!?)\]]", " ", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    # Unicode: compatibility forms (ligatures, full width, superscripts, ℓ), then symbols
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.translate(UNICODE_TABLE)
    # LaTeX
    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r"\\[\'\"`^~=.]\s*\{?([A-Za-z])\}?", r"\1", text)          # accents: G\"odel -> Godel
    text = re.sub(r"\\[uvHtcdbk]\s*\{([A-Za-z])\}", r"\1", text)
    text = re.sub(r"\\(L|l|O|o|ss|ae|AE|oe|OE|aa|AA)\s*\{\}", r"\1", text)      # Polyak-\L{}ojasiewicz
    text = re.sub(r"\\([%&#_$])", r"\1", text)                                 # escaped characters
    text = re.sub(r"\\(?:cite[tp]?|citep|citet|ref|eqref|label|footnote|footnotetext|url|thanks|vspace|hspace)\*?"
                  r"\s*\{[^{}]*\}", " ", text)
    for _ in range(2):                                                         # nested styles
        text = STYLE.sub(r"\1", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r" sqrt(\1)", text)
    text = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1 / \2", text)
    text = re.sub(r"\\([A-Za-z]+)", lambda m: f" {LATEX.get(m.group(1), m.group(1))} ", text)
    text = re.sub(r"\\.", " ", text)                                            # \( \) \[ \] \, \; \\ ...
    text = re.sub(r"[$`{}^_]", " ", text)
    # boilerplate: labels at the start, copyright at the end, and '~' (kept only as 'approximately',
    # as in ~10%; LaTeX uses it as a non-breaking space). Repeated until nothing changes.
    text = tidy(text)
    while True:
        before = text
        text = re.sub(r"^abstract\s*[.:\-]+\s*", "", text, flags=re.I)          # 'Abstract:' / 'Abstract -'
        text = re.sub(r"^ABSTRACT\b\s*", "", text)
        matches = list(COPYRIGHT.finditer(text))
        if matches and len(text) - matches[-1].start() < 300:                 # a trailing copyright line
            text = text[:matches[-1].start()]
        text = re.sub(r"\ball rights reserved\.?", " ", text, flags=re.I)
        text = re.sub(r"~(?![\dA-Za-z])|(?<=[^\s(])~", " ", text)
        text = tidy(text)
        if text == before:
            break
    return text.strip()


def clean_abstract(abstract):
    """(cleaned abstract, status). Status: ok, trimmed (cut to MAX_WORDS), too_short or missing."""
    text = clean_text(abstract)
    words = text.split()
    if not words:
        return "", "missing"
    if len(words) < MIN_WORDS:
        return "", "too_short"
    if len(words) > MAX_WORDS:
        return " ".join(words[:MAX_WORDS]), "trimmed"
    return text, "ok"


def embedding_text(title="", abstract=""):
    """The text to embed for a query: 'title. abstract', or whichever part is given.
    Same cleaning as the corpus; a short query is kept (only the corpus drops abstracts under 15 words)."""
    t = clean_text(title).rstrip(" .")
    a, status = clean_abstract(abstract)
    if status == "too_short":
        a = clean_text(abstract)
    return ". ".join(part for part in (t, a) if part)


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_rows(papers, keep, drop_empty=False, report=None):
    """Cleaned title, abstract and text of every record (with the fields in keep). report: a dict that gets
    counts and examples, for the summary main() prints."""
    out, status, changed, examples, lengths = [], Counter(), Counter(), [], []
    for p in papers:
        raw = p.get("abstract") or ""
        title = clean_text(p.get("title")).rstrip(" .")
        abstract, s = clean_abstract(raw)
        text = ". ".join(part for part in (title, abstract) if part)
        if drop_empty and not text:
            continue
        out.append({"paperId": p["paperId"], **{k: p.get(k) for k in keep},
                    "title": title, "abstract": abstract, "abstract_status": s, "text": text})
        if report is None:
            continue
        status[s] += 1
        if raw.strip() and abstract != re.sub(r"\s+", " ", raw).strip():
            changed["changed by cleaning"] += 1
            if re.search(r"\$|\\[A-Za-z]", raw):
                changed["had LaTeX"] += 1
                examples.append(raw)
            if re.search(r"<[A-Za-z/]|&[#a-zA-Z0-9]+;", raw):
                changed["had HTML tags or entities"] += 1
            if re.search(r"https?://|www\.", raw):
                changed["had URLs"] += 1
        lengths.append(len(text.split()))
    if report is not None:
        report.update(total=len(papers), status=status, changed=changed, examples=examples, lengths=lengths)
    return out


def corpus_texts(data="s2_data", report=None):
    """Your papers' texts for embedding (from papers_final.jsonl)."""
    return clean_rows(read_rows(os.path.join(data, "papers_final.jsonl")), ("conference", "year"), report=report)


def outside_texts(data="s2_data", report=None):
    """The texts of the outside papers that have a title or abstract (from outside_papers.jsonl, written by
    fetch_outside.py); [] if there is no such file."""
    path = os.path.join(data, "outside_papers.jsonl")
    if not os.path.exists(path):
        return []
    return clean_rows(read_rows(path), ("year", "venue", "cited_by_in_set"), drop_empty=True, report=report)


def summary(label, texts, report):
    n = len(texts)
    print(f"{label}: {n:,} texts" + (f" ({report['total'] - n:,} without title or abstract left out)"
                                     if report["total"] > n else ""))
    print("  abstract status: " + ", ".join(f"{k} {v:,} ({100 * v / max(n, 1):.1f}%)"
                                            for k, v in report["status"].most_common()))
    if report["changed"]:
        print("  " + ", ".join(f"{k}: {v:,}" for k, v in report["changed"].most_common()))
    lengths = sorted(report["lengths"])
    if lengths:
        print(f"  words per text (title + abstract): median {statistics.median(lengths):.0f}, "
              f"95% under {lengths[int(len(lengths) * 0.95)]}, longest {lengths[-1]}")


def main():
    mine, other = {}, {}
    summary("Your papers (s2_data/papers_final.jsonl)", corpus_texts(report=mine), mine)
    if os.path.exists(os.path.join("s2_data", "outside_papers.jsonl")):  # written by fetch_outside.py
        print()
        summary("Outside papers (s2_data/outside_papers.jsonl)", outside_texts(report=other), other)
    examples = mine["examples"] + other.get("examples", [])
    random.seed(0)
    print("\nThree random sentences with LaTeX, before and after cleaning:")
    for raw in random.sample(examples, min(3, len(examples))):
        sentence = next((s for s in re.split(r"(?<=[.!?])\s+", raw) if re.search(r"\$|\\[A-Za-z]", s)), raw)
        print(f"  before: {sentence.strip()[:220]}")
        print(f"  after:  {clean_text(sentence)[:220]}\n")
    print("Nothing was written: corpus_texts() and outside_texts() make these texts in your own code.")


if __name__ == "__main__":
    main()
