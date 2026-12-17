"""Self-contained reading map. Corpus strings are always escaped."""

from html import escape

STYLE = """
:root{font:16px/1.55 system-ui,sans-serif;color:#172f36;background:#f6f5ef}
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:4vw}
a{color:#11685d;text-underline-offset:.18em}header{padding-bottom:1.6em}
h1,h2{font:normal clamp(2rem,5vw,3.5rem)/1.12 Georgia,serif;margin:.35em 0}
h2{font-size:1.85rem;margin-top:1.1em}h3{font-size:1.1rem}
small,.meta{color:#4a6266;font-size:.86rem}strong{color:#0e5a50}
.eyebrow{letter-spacing:.15em;text-transform:uppercase;color:#006958;font-size:.73rem;font-weight:700}
nav{display:flex;gap:.5em;flex-wrap:wrap}nav a{background:#dfede7;padding:.4em .8em;border-radius:4px}
section{border-top:1px solid #bacbc6;padding-bottom:1em}
article{background:white;padding:1em 1.2em;margin:.6em 0;border-left:3px solid #bccfc8;overflow-wrap:anywhere}
article.rep{border-color:#12806b}summary{cursor:pointer}details{margin:.5em 0}
.note{background:#fff0cf;padding:.6em 1em;color:#70431a}
ol,ul{padding-left:1.35em}li{margin:.35em 0}article p{max-width:85ch}
@media print{body{background:white;padding:0}article{break-inside:avoid}nav{display:none}}
"""


def render(result):
    papers = result["papers"]
    directions = result["directions"]
    labels = {g["id"]: escape(g["label"]) for g in directions}
    title = escape(result["topic"])
    trace = result["trace"]
    parts = [
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title} · Literature map</title><style>{STYLE}</style><body><header>",
        '<div class="eyebrow">Literature map &nbsp; / &nbsp; Core corpus</div>',
        f"<h1>{title}</h1><p>{len(papers)} papers · {len(directions)} directions · "
        f'{len(result["unassigned"])} unassigned · {len(result["citations"])} recorded links</p>',
    ]
    if result.get("illustration"):
        parts.append(
            '<p class="note">Illustration with fictional papers and hand-constructed vectors.</p>'
        )
    if result.get("notice"):
        parts.append('<p class="note">' + escape(result["notice"]) + "</p>")
    parts.extend(f'<p class="note">{escape(w)}</p>' for w in result["warnings"])
    parts.append("<nav>")
    parts.extend(f'<a href="#g{i}">{label}</a>' for i, label in labels.items())
    parts.append(
        '<a href="#links">Connections</a><a href="#search">Search record</a></nav></header>'
    )

    def name(k):
        return escape(papers[k]["title"])

    def card(key, g=None):
        doc = papers[key]
        rep = g and key == g["representative"]
        parts.append('<article class="rep">' if rep else "<article>")
        if rep:
            parts.append(
                '<div class="eyebrow">Representative · mean peer similarity '
                f'{g["typicality"]:.3f}</div>'
            )
        parts.append(f"<b>{name(key)}</b>")
        fields = [escape(str(doc[k])) for k in ("conference", "year") if doc.get(k)]
        if g and key in g["anchors"]:
            fields.append("Anchor")
        if doc["truncated"]:
            fields.append("Embedding used truncated text")
        if doc["empty_references"]:
            fields.append("No references recorded")
        fields.extend(f'<a href="#g{i}">{labels[i]}</a>' for i in doc["groups"])
        parts.append('<div class="meta">' + " · ".join(fields) + "</div>")
        parts.append("<details><summary>Evidence and abstract</summary>")
        parts.append(f'<p>{escape(doc["abstract"]) or "Title only"}</p>')
        if g:
            info = g["evidence"][key]
            parts.append(f'<strong>Membership support {info["score"]:.3f}</strong>')
            for peer in info["peers"]:
                terms = ", ".join(escape(x["term"]) for x in peer["tokens"])
                parts.append(
                    f'<p>Shared with <i>{name(peer["anchor"])}</i> · {len(peer["tokens"])} terms · {terms}</p>'
                )
        parts.append(
            f'<small>Core ID {escape(key)} · topic rank {doc["topic_rank"]}'
            f' · {escape(", ".join(doc["origins"]))}</small></details></article>'
        )

    for g in directions:
        i = g["id"]
        status = " · tentative" if g["tentative"] else ""
        parts.append(
            f'<section id="g{i}"><h2>{labels[i]}</h2><p class="meta">'
            f'{len(g["members"])} of {g["total"]} matching papers shown{status}</p>'
        )
        for key in sorted(g["members"], key=lambda k: k != g["representative"]):
            card(key, g)
        parts.append("</section>")
    if result["unassigned"]:
        parts.append("<section><h2>Unassigned matches</h2>")
        for key, reason in result["unassigned"].items():
            parts.append(
                "<small>"
                + (
                    "Group outside the display budget"
                    if reason == "hidden_by_budget"
                    else "Insufficient group evidence"
                )
                + "</small>"
            )
            card(key)
        parts.append("</section>")
    parts.append('<section id="links"><h2>Connections</h2>')
    for link in result["shared"]:
        a, b = link["groups"]
        parts.append(
            f"<p><strong>{labels[a]} and {labels[b]}</strong> share "
            + ", ".join(name(k) for k in link["papers"])
            + ".</p>"
        )
        if link["duplicate_warning"]:
            parts.append(
                '<p class="note">These groups look very similar at the current display limit.</p>'
            )
    parts.append(
        '<p class="meta">Arrows indicate recorded references among displayed papers. '
        "They do not establish influence or prerequisites.</p><ul>"
    )
    parts.extend(f"<li>{name(i)} → {name(j)}</li>" for i, j in result["citations"])
    parts.append(
        '</ul></section><section id="search"><h2>Search record</h2>'
        f'<p>{trace["screened"]} passed the topic screen · {trace["inspected"]} inspected '
        f'· {trace["charged"]} search positions used</p><ol>'
    )
    for t in trace["turns"]:
        if "gain" in t:
            status = "closed" if t["closed"] else "renewed"
            parts.append(
                f'<li>{labels.get(t["direction"], "Other direction")} · '
                f'exclusive gain {t["gain"]:+.3f} · search {status}</li>'
            )
        else:
            parts.append(f'<li>Topic continuation · {t["cost"]} positions</li>')
    parts.append("</ol></section></body></html>")
    return "".join(parts)
