"""Empirical figures for the corpus and evaluation sections."""
import numpy as np

from report_art import (Drawing, INK, GREY, SUBTLE, SILVER, PAPER, WARM, CLAY,
                        BROWN, BLUE, NAVY, SEA, GREEN, guides, series)
from figure_tools import data, records, mark, stems, pointer, outline, matrix, color_scale


def attention():
    record = data("attention")
    links = np.zeros((15, 15), dtype=int)
    for src, dst in record["edges_by_rank"]:
        links[src-1, dst-1] = 1
    counts = links.sum(axis=0)
    d = Drawing(87)
    d.panel(.5, 3, "a")
    step, x, y = 4.03, 12.9, 14.1
    ranks = np.arange(1, 16)
    fills = [["white" if not v else CLAY if j == 10 else SEA for j, v in enumerate(row)]
             for row in links]
    matrix(d, x, y, [[""]*15]*15, step, fills=fills, rows=ranks, cols=ranks,
           fs=9, grid="#9ba0a1", axes_color=GREY)
    d.text(x+7.5*step, 4, "Rank of cited paper")
    d.text(2.6, y+7.5*step, "Rank of citing paper", rotation=90)
    outline(d, x+10*step, y, step, 15*step, BROWN, 1.1)
    d.arrow((x+10.5*step, 79.1), (x+10.5*step, 75.1), color=BROWN)
    d.text(x+10.5*step, 82.2, "Transformer paper", 10)
    d.panel(80, 3, "b")
    ax = d.axes(98, 3, 65, 26.5)
    stems(ax, ranks, counts, SEA, GREEN, 4.9)
    stems(ax, [11], [counts[10]], CLAY, BROWN, 5.6)
    ax.set(xlim=(.4, 15.6), ylim=(-.6, 15.7), xticks=ranks, yticks=[0, 7, 14],
           ylabel="Citations in list", xlabel="Rank of cited paper")
    pointer(ax, "14 papers", (11, 14), (7, 12), -.18)
    d.panel(80, 47, "c")
    ax = d.axes(98, 47, 65, 26.8)
    years = np.array(list(record["cited_by_year"]), int)
    amount = np.array(list(record["cited_by_year"].values()))
    ax.bar(years, amount, width=.78, color=CLAY, edgecolor=BROWN, lw=.6)
    ax.bar(years[-1], amount[-1], width=.78, color="white", edgecolor=BROWN, lw=.75, hatch="////")
    ax.set(xlim=(2016.35, 2026.7), ylim=(0, 3100), xticks=[2017, 2020, 2023, 2026],
           yticks=[0, 1000, 2000, 3000], ylabel="Citations in collection", xlabel="Year of citing paper")
    pointer(ax, "2,687", (2025, 2700), (2021, 2650), -.18)
    return d


def corpus():
    record = data("citation_matrices")
    d = Drawing(110)
    width, y = 58.65, 13.35
    for k, (name, x, row) in enumerate([("year", 15, 15), ("venue", 104, 5)]):
        raw = np.asarray(record["by_"+name])
        prop = raw / raw.sum(axis=1, keepdims=True)
        n = len(raw)
        step = width/n
        d.panel([.45, 82.3][k], 3.1, "ab"[k])
        d.text(x+width/2, 3.3, "Cited " + name)
        if k == 0:
            cols = [str(i)[2:] if i % 2 == 0 else "" for i in record["years"]]
            rows = [str(i) if i % 2 == 0 or i == 2025 else "" for i in record["years"]]
            rows[14] = rows[16] = ""
            d.text(1.85, y+width/2, "Citing year", rotation=90)
        else:
            cols = list(range(1, n+1))
            rows = [f"{i+1}  {v}" for i, v in enumerate(record["venues"])]
        matrix(d, x, y, [[""]*n]*n, step, rows=rows, cols=cols, scale=prop,
               fs=9.35, axes_color=GREY, grid="#b5b5b5")
        outline(d, x, y+row*step, width, step, GREEN)
        largest = prop[row].argmax()
        outline(d, x+largest*step, y+row*step, step, step, INK, 1)
        d.arrow((x+width+3.1, y+(row+.5)*step), (x+width+.3, y+(row+.5)*step),
                color=GREEN, lw=.72, length=1.3)
        d.panel([.45, 82.3][k], 76, "cd"[k])
        ax = d.axes(x, 77, width, 20)
        stems(ax, np.arange(n), prop[row]*100, CLAY, BROWN)
        ax.set(xlim=(-.5, n-.5), ylim=(0, [25, 50][k]), yticks=[0, 10, 20] if not k else [0, 20, 40],
               ylabel="Share (%)")
        tick = [0, 4, 8, 12, 16] if not k else np.arange(n)
        ax.set_xticks(tick, [i+2010 for i in tick] if not k else cols)
        ax.set_xlabel(["Cited year", "Cited venue"][k])
        pointer(ax, ["2024", "CVPR"][k], (largest, 100*prop[row, largest]),
                [(8, 18), (2.1, 36)][k], .18, size=9.5)
    d.text(84.5, 98.0, "Share", 9.6)
    color_scale(d, 76.5, 102.0, 16.0, [(0, "0"), (1, "1")])
    return d


def graph_results():
    results = data("foundation/gold_eval_results")["global_pool"]["tier1"]
    metrics = results["metrics"]
    methods = ["indeg", "pagerank", "A_authority", "F_foundation", "S_seminal"]
    d = Drawing(88)
    names = ["Citations", "PageRank", "Authority", "Foundation", "Global"]
    y = np.arange(5)
    n = results["n_gold"]
    d.panel(.5, 3, "a")
    ax = d.axes(8, 8, 59.6, 49)
    ax.set(xlim=(12, 36), ylim=(4.55, -.55), yticks=y,
           xticks=[15, 20, 25, 30, 35], xlabel=f"Winners found (out of {n})")
    ax.set_yticklabels([])
    for i, name in enumerate(names):
        row = metrics[methods[i]]
        a, b = [round(n * row[key]) for key in ("recall_100", "recall_500")]
        ax.plot([a, b], [i, i], color=GREY, lw=.84)
        mark(ax, a, i, SEA, GREEN, "o", 5.8)
        mark(ax, b, i, CLAY, BROWN, "s", 5.4)
        ax.text(a-1.15, i, str(a), ha="right", va="center", fontsize=10.5)
        ax.text(b+1.15, i, str(b), ha="left", va="center", fontsize=10.5)
        d.text(83, 8+49*(i+.55)/5.1, "Citation count" if i == 0 else name, 10.1)
    d.panel(93, 3, "b")
    ax = d.axes(98.4, 8, 64.2, 49)
    ax.set(xlim=(94, 100), ylim=(4.55, -.55), yticks=y, xticks=[94, 95, 96, 97, 98, 99, 100],
           xlabel="Mean percentile of award winners")
    ax.set_yticklabels([])
    for i, name in enumerate(names):
        row = metrics[methods[i]]
        m, (lo, hi) = row["mean_percentile"], row["mean_ci95"]
        ax.errorbar(m, i, xerr=[[m-lo], [hi-m]], capsize=2.8, color=NAVY, lw=1, capthick=.8)
        mark(ax, m, i, BLUE, NAVY, "o", 6.2)
    for x, name, fc, ec, m in [(15, "Top 100", SEA, GREEN, "o"), (42, "Top 500", CLAY, BROWN, "s")]:
        d.base.plot(x, 3.1, m, ms=5.25, mec=ec, mfc=fc, mew=.7)
        d.text(x+2.8, 3.1, name, 9.7, ha="left")
    d.panel(.5, 70, "c")
    rho = {r["metric"]: float(r["rho_year"]) for r in records("table_metrics")}
    keys = ["indeg", "pagerank", "hits_auth", "S_seminal", "S_seminal_cohort", "S_window"]
    labels = ["Citations", "PageRank", "HITS", "Global", "Cohort", "Window"]
    for j, name in enumerate(labels):
        x, mid = 19+j*25.8, 79.25
        d.text(x, 70.8, "Five-year" if name == "Window" else name, 9.7)
        d.line((x-11, mid), (x+11, mid), color=SILVER, lw=.68)
        d.line((x, mid-1.95), (x, mid+1.95), color=GREY, lw=.6)
        v = rho[keys[j]]
        d.line((x, mid), (x+v*15.6, mid), color=GREY, lw=.92)
        d.dot(x+v*15.6, mid, .96, BLUE if v < 0 else CLAY, NAVY if v < 0 else BROWN, lw=.65)
        d.text(x, 85, f"{v:+.3f}".replace("-", "−"), 9.5, GREY)
    d.text(2, 79.25, r"$\rho$", 12)
    return d


def draft_results():
    study, aux = data("studies")["draft"], data("figure_data")
    d = Drawing(78)
    d.panel(.4, 3, "a")
    ax = d.axes(14.2, 11.3, 38.5, 49.3)
    x, y = np.array(study["alpha"]), np.array(study["validation_ndcg"])
    ax.plot(x, y, color=SEA, lw=1.86)
    mark(ax, x, y, CLAY, BROWN, size=4.65)
    best = np.argmax(y)
    guides(ax, x[best])
    pointer(ax, "0.4389", (x[best], y[best]), (.43, .4398), .2, size=9.6)
    ax.set(xlim=(.176, .625), ylim=(.421, .442), xticks=[.2, .3, .4, .5, .6],
           yticks=[.425, .430, .435, .440], xlabel=r"Model weight $\alpha$")
    d.text(33, 4.8, "Validation NDCG@10", 10.25)
    for k, name in enumerate(["draft_ndcg", "draft_recall"]):
        left = [69, 124][k]
        d.panel(left-12.8, 3, "bc"[k])
        d.text(left+18.9, 4.8, ["Test NDCG", "Recall within candidates"][k], 10.35)
        ax = d.axes(left, 11.3, 39, 49.3)
        styles = [(PAPER, GREY, "v"), (SEA, GREEN, "o"), (BLUE, NAVY, "s"), (CLAY, BROWN, "^")]
        for (label, vals), (fc, ec, m) in zip(aux[name].items(), styles):
            series(ax, aux["cutoff"], vals, fc, ec, m, label, lw=1.55, size=4.9)
        ax.set(xlim=(5, 55), ylim=[(.18, .49), (.08, .58)][k], xticks=[10, 20, 30, 40, 50],
               yticks=[np.arange(.2, .46, .05), np.arange(.1, .56, .1)][k], xlabel=r"Cutoff $k$")
        if k:
            handles, names = ax.get_legend_handles_labels()
    d.fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.645, -.013),
                 ncol=4, handlelength=1.7, handletextpad=.55, fontsize=9.65, frameon=False)
    return d


def selection():
    study = data("studies")["topic"]
    d = Drawing(76.3)
    d.panel(.4, 3, "a")
    ax = d.axes(15.8, 10.5, 62, 52)
    sizes = [str(n) for n in study["development_depth"]]
    x = np.log10(study["development_depth"])
    ax.set(xlim=(x.min()-.08, x.max()+.09), ylim=(18, 61), yticks=[20, 30, 40, 50, 60],
           ylabel="References found (%)", xlabel="Number of candidates")
    ax.set_xticks(x, sizes)
    ax.minorticks_off()
    guides(ax, x[2])
    ax.plot(x, study["pool_recall"], lw=1.95, color=SEA)
    mark(ax, x, study["pool_recall"], CLAY, BROWN, size=5.9)
    pointer(ax, "46.6%", (x[2], 46.6), (2.43, 50.2))
    d.text(46, 4.35, "TaxoBench-CS (development)", 10.4)
    d.panel(81.4,3,"b")
    a = d.axes(99.1,10.5,62,52)
    a.set(xlim=(x.min()-.08,x.max()+.09),ylim=(1.40,1.80),yticks=[1.4,1.5,1.6,1.7,1.8],
          ylabel=r"Selection score $U$",xlabel="Number of candidates")
    a.set_xticks(x,sizes)
    guides(a,x[2])
    for i,(key,fc,ec,shape) in enumerate([("utility_one",SEA,GREEN,"o"),
                                          ("utility_two",CLAY,BROWN,"s")]):
        series(a,x,study[key],fc,ec,shape,str(i+1),size=5.7)
        xx = [94.8, 129.6][i]
        d.base.plot(xx,4.3,shape,ms=5.4,mec=ec,mfc=fc,mew=.72)
        d.text(xx+2.9,4.3,["Equal weights", "2× citation weight"][i],9.9,ha="left")
    pointer(a,"1.718",(x[2],study["utility_one"][2]), (2.69,1.628),.2,size=9.6)
    return d


def topic_results():
    study = data("studies")["topic"]
    d = Drawing(76.3)
    d.panel(.4, 3, "a")
    a = d.axes(25,10.5,52.4,52)
    a.set(xlim=(.10,2.28),ylim=(2.52,-.52),xticks=[.5,1,1.5,2],xlabel="Matches per list")
    labels = ["TaxoBench-CS\n(test)", "TaxoBench\n(full)", "TaxoBench\n(reduced)"]
    a.set_yticks([0, 1, 2], labels, fontsize=9.1)
    for i, row in enumerate(study["matches"]):
        a.plot([min(row[-3:]), max(row[-3:])], [i,i], color=GREY,lw=.87)
        for v,(fc,ec,shape) in zip(row[-3:],[(SEA,GREEN,"o"),(CLAY,BROWN,"s"),(BLUE,NAVY,"^")]):
            mark(a,v,i,fc,ec,shape,size=4.35)
    for xx,lab,fc,ec,shape in [(6,"Hybrid RRF",SEA,GREEN,"o"), (30,"Citations only",CLAY,BROWN,"s"),
                                (58,"Our method",BLUE,NAVY,"^")]:
        d.base.plot(xx,4.3,shape,ms=5.25,mec=ec,mfc=fc,mew=.7)
        d.text(xx+2.5,4.3,lab,9.1,ha="left")
    d.panel(81.4, 3, "b")
    ax = d.axes(108, 10.5, 53.8, 52)
    ax.set(xlim=(-.1, 1.31), ylim=(2.52, -.52), xticks=[0, .4, .8, 1.2],
           xlabel="Difference in matches per list")
    ax.set_yticks([0, 1, 2], labels, fontsize=9.1)
    guides(ax, 0)
    for i, (key, label, fc, ec, shape) in enumerate([
        ("delta_fusion", "Hybrid RRF", SEA, GREEN, "o"), ("delta_citations", "Citations only", CLAY, BROWN, "s")
    ]):
        for j, (m, lo, hi) in enumerate(study[key]):
            y = j + (i-.5)*.37
            ax.errorbar(m, y, xerr=[[m-lo], [hi-m]], color=ec, lw=1.05, capsize=3.1, capthick=.75)
            mark(ax, m, y, fc, ec, shape, 5.6)
        xx = [104, 133][i]
        d.base.plot(xx, 4.3, shape, ms=5.25, mec=ec, mfc=fc, mew=.7)
        d.text(xx+2.5, 4.3, label, 9.9, ha="left")
    return d


def cohorts():
    """Follow all complete publication cohorts, once in calendar time and once by age."""
    years = data("citation_matrices")
    papers = data("corpus")["by_year"]
    by_year = np.array(years["by_year"])
    cohorts = range(2010, 2021)
    paths = {}
    for year in cohorts:
        j = years["years"].index(year)
        following = by_year[j+1:years["years"].index(2025)+1, j]
        paths[year] = np.r_[0, following.cumsum() / papers[str(year)]]

    d = Drawing(68)
    special = {2015: (SEA, GREEN, "o"), 2019: (CLAY, BROWN, "s")}
    for panel, left in enumerate([13.7, 70.6]):
        d.panel([.4, 60][panel], 3.2, "ab"[panel])
        ax = d.axes(left, 9.7, 44, 44.1)
        for year in cohorts:
            if year in special:
                continue
            y = paths[year]
            x = np.arange(len(y))
            if panel:
                x, y = x[:6], y[:6]
            else:
                x += year
            ax.plot(x, y, color="#c3c9cb", lw=.83)
        for year, (face, line, shape) in special.items():
            y = paths[year]
            x = np.arange(len(y))
            if panel:
                x, y = x[:6], y[:6]
            else:
                x += year
            series(ax, x, y, face, line, shape, str(year), lw=1.95, size=4.45)
        if panel:
            ax.set(xlim=(-.2, 5.2), ylim=(-1.6, 37), yticks=[0, 10, 20, 30],
                   xticks=np.arange(6), xlabel="Years since publication")
        else:
            ax.set(xlim=(2009.45, 2025.65), ylim=(-2.3, 57), yticks=np.arange(0, 51, 10),
                   xticks=[2010, 2015, 2020, 2025], ylabel="Citations per paper", xlabel="Citing year")
            handles, labels = ax.get_legend_handles_labels()
    d.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.207, 1.021),
                 ncol=2, handlelength=1.9, columnspacing=1.45, handletextpad=.48,
                 fontsize=9.85, frameon=False)
    d.panel(117.1, 3.2, "c")
    d.text(129.85, 6.6, "To 2025", 9.7)
    d.text(155.75, 6.6, "Five years", 9.7)
    full = sorted(cohorts, key=lambda year: -paths[year][-1])
    fixed = sorted(cohorts, key=lambda year: -paths[year][5])
    for year in sorted(cohorts, key=lambda v: v in special):
        y1, y2 = [12.1+5.12*order.index(year) for order in (full, fixed)]
        face, line, shape = special.get(year, ("white", "#a3a9ab", "o"))
        strong = year in special
        d.line((132.6, y1), (152.2, y2), color=line, lw=1.26 if strong else .71)
        for x, y in [(132.6, y1), (152.2, y2)]:
            d.base.plot(x, y, shape, ms=5.35 if strong else 4.65, mec=line, mfc=face,
                        mew=.73, zorder=6)
        for x, y, ha in [(129.9, y1, "right"), (154.8, y2, "left")]:
            d.text(x, y, str(year), 9.55, INK if strong else GREY, ha=ha)
    return d


def peer_groups():
    """All year/topic groups, followed by one column at the 30-paper boundary."""
    table = records("cohort_sizes")
    years = [int(r["year"]) for r in table]
    counts = np.array([[int(r[str(j)]) for j in range(20)] for r in table])
    d = Drawing(84)
    d.panel(.3, 3, "a")
    d.text(54.5, 3.5, "Eligible papers by topic and year")
    x, y, step = 13, 13, 4.12
    def shade(n):
        return BLUE if n < 30 else WARM(.1+.63*np.log(n/30)/np.log(650/30))
    matrix(d, x, y, [[""]*20 for _ in years], step, rows=years, cols=range(20), fs=8.6,
           fills=[[shade(n) for n in row] for row in counts], grid="white")
    outline(d, x, y, 20*step, len(years)*step, GREY, .65)
    outline(d, x+4*step, y, step, len(years)*step, INK, 1.1)
    for j, (n, label) in enumerate(zip([14,30,100,300,600], ["< 30", "30", "100", "300", "600"])):
        xx = 13+j*17.1
        d.box(xx, 76.4, 4.4, 3.5, shade(n), GREY, .5)
        d.text(xx+5.8, 78.15, label, 9.2, ha="left")
    d.panel(100, 3, "b")
    d.text(136.5, 3.5, "Topic 4   Graph networks")
    ax = d.axes(111, 12.5, 52, 58)
    ax.set(xlim=(0, 320), ylim=(2023.5, 2009.5), xticks=[0, 100, 200, 300],
           yticks=years, xlabel="Papers in the group")
    ax.tick_params(labelsize=8.6)
    ax.barh(years, counts[:, 4], height=.63, edgecolor=GREY, lw=.54,
            color=[BLUE if n < 30 else SEA for n in counts[:, 4]])
    ax.axvline(30, color=INK, lw=.85, dashes=(3,1.6))
    for yr in [2016, 2017]:
        value = counts[yr-years[0], 4]
        ax.text(max(41, value+10), yr, f"{value}", fontsize=9.8, va="center")
    pointer(ax, "Minimum of 30", (30,2011), (99,2012.2), ha="left", size=9.4)
    return d


def audit():
    """Label counts for every sampled citation and Wilson intervals after excluding unsure pairs."""
    stats = data("foundation/audit_results")["strata"]
    groups = ["strong", "mid", "weak"]
    roles = ["uses", "extends", "compare", "background", "unsure"]
    colors = [SEA, "#489e96", CLAY, BLUE, "white"]
    d = Drawing(57)
    d.panel(.3, 3, "a")
    d.text(55, 3.5, "Label counts out of 70 citations per group")
    d.panel(101.5, 3, "b")
    d.text(136, 3.5, "Uses or extends")
    for j, (role, x, y) in enumerate(zip(roles, [13, 36, 62, 13, 46], [45, 45, 45, 52, 52])):
        d.box(x, y-1.7, 4.7, 3.4, colors[j], GREY, .55)
        d.text(x+6, y, role.title(), 9.65, ha="left")
    ax = d.axes(109, 7, 53.5, 32)
    ax.set(ylim=(2.5, -.7), xlim=(0, 36), xticks=[0,10,20,30], yticks=[],
           xlabel="Share of decided pairs (%)")
    for i, group in enumerate(groups):
        row = stats[group]
        y = 14+10*i
        d.text(23, y, ["Strong", "Intermediate", "Weak"][i], 9.8, ha="right")
        x = 25
        for role, color in zip(roles, colors):
            count = row["label_counts"].get(role, 0)
            if not count:
                continue
            d.box(x, y-3.2, count, 6.4, color, GREY, .57)
            if count >= 5:
                d.text(x+count/2, y, str(count), 9.8, INK)
            else:
                d.text(x+count+1.1, y, str(count), 9.6, ha="left")
            x += count
        m = row["pos_rate"]*100
        lo, hi = np.array(row["wilson_ci95"])*100
        ax.errorbar(m, i, xerr=[[m-lo],[hi-m]], fmt="none", capsize=3, color=NAVY, lw=1)
        mark(ax, m, i, SEA, GREEN, "o", 6)
        ax.text(m, i-.15, f"{m:.1f}%", va="bottom", ha="center", fontsize=9.4)
    return d
