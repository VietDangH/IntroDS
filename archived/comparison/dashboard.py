"""Build an offline, aggregate results and example browser from the saved output."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).parent
R = BASE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def payload():
    tables = {}
    samples = {}
    for name, path in [("primary", R), ("follow", R / "ungated")]:
        samples[name] = read(path / "sample_query.json")
        with (path / "summary.csv").open(encoding="utf8") as stream:
            tables[name] = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    topics = read(R / "split.json")
    example = read(R / "examples.json")
    details = {
        qid: {"q": topics[qid]["query"], "papers": papers, "sets": {}}
        for qid, papers in example.items()
    }
    for raw in (R / "test.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(raw)
        if r["k"] == 15 and r["method"] in ("OldFinal", "Current", "Combined"):
            details[r["qid"]]["sets"][r["method"]] = r["ids"]
    return dict(tables=tables, samples=samples, examples=details)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which papers cover a topic?</title>
<style>
:root{font:16px/1.5 system-ui,sans-serif;background:#f8f7f2;color:#172f35}
body{max-width:1040px;margin:0 auto;padding:36px 5vw}h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.08}
h1{font-size:clamp(2.4rem,5vw,4.4rem);margin:.38em 0}h2{font-size:2rem;margin:1.25em 0 .6em}
.eyebrow{font-size:.76rem;letter-spacing:.15em;text-transform:uppercase;font-weight:700;color:#226757}
p{max-width:82ch} .note{color:#435963;font-size:.91rem}.data{overflow:auto}
select,button{font:inherit;color:inherit;border:1px solid #b4bfbb;background:white;border-radius:5px;padding:.5rem;max-width:100%}
label{font-size:.91rem;display:grid;gap:.4rem}.inputs{display:flex;gap:1rem;flex-wrap:wrap}
#plot{padding:1rem 0}.bar{display:grid;grid-template-columns:10em 1fr 4em;align-items:center;margin:.8rem 0}
.track{background:#e7e9e4;height:1.6em} .fill{height:100%}.num{text-align:right;font-variant-numeric:tabular-nums}
table{font-size:.91rem;min-width:600px;width:100%;border-spacing:0;background:white}th,td{text-align:right;padding:.55em .8em;border-bottom:1px solid #dbe0dd;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}th{background:#223e45;color:white}tr.main{background:#e4efe9}
details{margin-top:1rem}summary{cursor:pointer;padding:.5em 0;font-weight:600}
.tag{display:inline-block;color:#095744;background:#e4efe9;padding:.12em .6em;font-size:.78rem;border-radius:3px}
#papers td:first-child{width:68%}#papers td{vertical-align:top}small{color:#476069;display:block}hr{border:none;border-top:1px solid #bdc7c3;margin-top:2em}
@media(max-width:600px){.bar{grid-template-columns:8em 1fr 3.2em;font-size:.88rem}}
</style></head><body>
<div class="eyebrow">Scientific paper recommendation &nbsp; / &nbsp; 13 December 2026</div>
<h1>Which papers cover a topic?</h1>
<p><b>E6 led the three systems in this comparison.</b> The 0.80 screen left 31 of 67 held-out topics with fewer than 15 results. Removing it produced full lists and a larger improvement for E6 than adding the proposed direction bonus.</p>
<p class="note">130,855 eligible papers · 89 development surveys · 67 held-out surveys · 59 held-out families with linked evidence</p>
<hr><h2>Distinct matches per topic</h2>
<p>One paper can represent at most one survey direction. Higher is better. The chart shows means over families, with each linked family weighted equally. Survey references provide partial evidence.</p>
<div class="inputs">
<label>Experiment<select id="mode"><option value="primary">Primary · cosine ≥ 0.80 or exact phrase</option><option value="follow">Exploratory · no gate</option></select></label>
<label>List size<select id="k"><option>5</option><option selected>15</option><option>30</option></select></label>
<label>Assessment<select id="view"><option value="primary">All eligible references</option><option value="outside_dev">Exclude development papers</option></select></label>
</div>
<div id="plot"></div>
<p class="note" id="caption"></p>
<div class="data"><table><thead><tr><th>System</th><th>Matches</th><th>Hits</th><th>Recall</th><th>Breadth</th><th>Fill</th></tr></thead><tbody id="main"></tbody></table></div>
<details><summary>Show controls and ablations</summary><div class="data"><table><thead><tr><th>Control</th><th>Matches</th><th>Hits</th><th>Recall</th><th>Breadth</th><th>Fill</th></tr></thead><tbody id="extra"></tbody></table></div></details>
<p class="note">Hits count listed papers. Recall divides hits by eligible references. Breadth counts paths touched, including overlap. Fill includes all topics. BM25, Dense, Hybrid and Open controls bypass the screen. E6 is the locked OldMethod-Final selector. See the reports for uncertainty intervals and the full comparison protocol.</p>
<hr><h2>Inspect the reading lists</h2>
<p>Compare the 15-slot primary lists on any held-out topic or view the separate “positional embeddings” example. A check indicates inclusion. A listed paper is present in the corresponding survey. Unlisted papers remain unjudged.</p>
<label>Topic<select id="topic"></select></label>
<p class="note" id="items"></p>
<div class="data"><table id="papers"><thead><tr><th>Core paper</th><th>E6</th><th>Current</th><th>Combined</th></tr></thead><tbody id="cards"></tbody></table></div>
<script>
const data=EMBEDDED_DATA;
const $=id=>document.getElementById(id),models=['OldFinal','Current','Combined'];
const names=['OldMethod-Final','Current','Combined'],colors=['#146a56','#486797','#b6682e'];
const fmt=x=>Number(x).toFixed(3),pct=x=>(100*x).toFixed(1)+'%';
function draw(){
 const rows=data.tables[$('mode').value].filter(r=>r.k===$('k').value&&r.view===$('view').value);
 const chosen=models.map(m=>rows.find(r=>r.method===m));
 const scale=Math.ceil(Math.max(...chosen.map(r=>Number(r.matched)))*2)/2;
 $('plot').innerHTML=chosen.map((r,i)=>'<div class="bar"><b>'+names[i]+'</b><div class="track"><div class="fill" style="background:'+colors[i]+';width:'+100*r.matched/scale+'%"></div></div><span class="num">'+fmt(r.matched)+'</span></div>').join('');
 $('caption').textContent=chosen[0].linked_surveys+' linked surveys in '+chosen[0].linked_families+' families. Scale from 0 to '+scale+'. '+($('mode').value==='follow'?'The adaptive follow-up reuses test topics.':'This is the frozen comparison.');
 function row(r,label){return '<tr>'+[label,fmt(r.matched),fmt(r.hits),pct(r.recall),pct(r.breadth),pct(r.fill)].map(t=>'<td>'+t+'</td>').join('')+'</tr>'}
 $('main').innerHTML=chosen.map((r,i)=>row(r,names[i])).join('');
 $('extra').innerHTML=rows.filter(r=>!models.includes(r.method)).sort((a,b)=>b.matched-a.matched).map(r=>row(r,r.method)).join('');
}
function lists(){
 const key=$('topic').value, obj=data.examples[key]||data.samples[key];
 const ids=[...new Set(models.flatMap(m=>obj.sets[m]))];
 $('items').textContent=ids.length+' distinct papers · '+models.map((m,i)=>names[i]+' '+obj.sets[m].length).join(' · ');
 $('cards').replaceChildren();
 for(const id of ids){
  const p=obj.papers[id],tr=$('cards').insertRow(),cell=tr.insertCell();
  cell.textContent=p.title; const sm=document.createElement('small');sm.textContent=p.year+' · '+id;cell.append(sm);
  if(p.known){const b=document.createElement('span');b.className='tag';b.textContent='Listed in survey';cell.append(b)}
  for(const m of models)tr.insertCell().textContent=obj.sets[m].includes(id)?'✓':'–';
 }
}
for(const key of ['primary','follow'])$('topic').add(new Option('Example · positional embeddings · '+(key==='primary'?'primary screen':'no gate'),key));
for(const [id,r] of Object.entries(data.examples).sort((a,b)=>a[1].q.localeCompare(b[1].q)))$('topic').add(new Option(r.q+' · '+id,id));
$('topic').value='2106.15561';$('topic').onchange=lists;
for(const name of ['k','mode','view'])$(name).onchange=draw;
draw();lists();
</script></body></html>"""


if __name__ == "__main__":
    content = json.dumps(payload(), ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    (BASE / "results.html").write_text(PAGE.replace("EMBEDDED_DATA", content), encoding="utf8")
