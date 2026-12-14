"""Worked examples with the same calculations as the retrieval and ranking code."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from report_art import (Drawing, INK, GREY, SUBTLE, SILVER, PAPER, WARM, CLAY,
                        BROWN, BLUE, NAVY, SEA, GREEN, guides, series)
from figure_tools import data, mark, pointer, outline, edge, matrix, color_scale, array


def views():
    """The same graph and coordinate order under two different edge masks."""
    d = Drawing(99)
    keys = "ABCDEQGH"
    offsets = [(8, 40), (38, 40), (3, 28), (23, 28),
               (43, 28), (12, 16.5), (34, 16.5), (23, 6)]
    links = ["CA", "DA", "DB", "EB", "QC", "QD", "GD", "GE", "GQ", "HQ", "HG"]
    start = np.zeros((8, 8), int)
    for i, j in links:
        start[keys.index(i), keys.index(j)] = 1
    for k, (x, omit) in enumerate([(5, ""), (61, "H"), (117, "HQ")]):
        d.panel(x-4.4, 3, "abc"[k])
        points = {key:(x+px, py) for key, (px, py) in zip(keys, offsets)}
        for i, j in links:
            missing = i in omit or j in omit
            edge(d, points[i], points[j], color=SILVER if missing else INK,
                 radius=1.98, directed=not missing, dash=(0, (2, 1.6)) if missing else "-")
        for key, (xx, yy) in points.items():
            fill = CLAY if key == "Q" else SEA if key in "CD" else "white"
            d.dot(xx, yy, 1.98, "white" if key in omit else fill,
                  SILVER if key in omit else INK, lw=.77)
            sx = 3.8 if key in "BHGE" else -3.8
            dy = 3.55 if key in "AB" else -2.9 if key == "D" else -1.8
            if key == "D":
                sx, dy = 0, 4.3
            if key == "G":
                sx, dy = 4.2, 0
            d.text(xx+sx, yy+dy, key, 10.3, SUBTLE if key in omit else INK)
        # Corresponding indexed matrix. Gray strips indicate excluded vertices.
        xx, yy, side = x+4.4, 53.3, 4.65
        d.panel(x-4.4, 49.8, "def"[k])
        values = [["" if i in omit or j in omit else str(start[a, b])
                   for b, j in enumerate(keys)] for a, i in enumerate(keys)]
        fills = [["#e4e6e6" if i in omit or j in omit else
                  (CLAY if "Q" in (i, j) else SEA) if start[a, b] else "white"
                  for b, j in enumerate(keys)] for a, i in enumerate(keys)]
        matrix(d, xx, yy, values, side, fills=fills, rows=keys, cols=keys, fs=9.2, grid="#b1b1b1")
        if k < 2:
            outline(d, xx, yy+5*side, 8*side, side, BROWN, .96)
        else:
            outline(d, xx, yy+5*side, 8*side, side, GREY, .7)
            outline(d, xx+5*side, yy, side, 8*side, GREY, .7)
        label = [r"$A$", r"$A_T$", r"$A_Q$"][k]
        d.text(x+23, 95.3, label, 12.4)
    return d


def credit():
    """Expand the recursion by length of path in a five-paper DAG."""
    d = Drawing(100)
    labels = "ABCDE"
    W = np.array([[0, 0, 0, 0, 0],
                  [1, 0, 0, 0, 0],
                  [1, 0, 0, 0, 0],
                  [0, .6, .4, 0, 0],
                  [0, .2, 0, .8, 0]])
    d.panel(.4, 3, "a")
    pos = dict(A=(6, 31), B=(23, 16), C=(23, 46), D=(42, 35), E=(56, 12))
    for i, j, x, y in [("B","A",12,20), ("C","A",12,42), ("D","B",28,28.8),
                       ("D","C",35,44), ("E","B",39,10.4), ("E","D",53,25)]:
        edge(d, pos[i], pos[j])
        v = W[labels.index(i), labels.index(j)]
        d.text(x, y, f"{v:g}", 10)
    for key, (xx, yy) in pos.items():
        d.dot(xx, yy, 2.2, SEA if key == "A" else CLAY if key == "E" else "white")
        d.text(xx, yy+(4.95 if key in "AD" else -5.2), key)
    d.panel(62, 3, "b")
    d.text(90, 4.4, r"Citation weights $W$", 10.8)
    matrix(d, 70, 14.4, [[f"{v:g}" for v in row] for row in W], 8, 6.6,
           rows=labels, cols=labels, scale=W*.73, fs=9.8, grid="#9e9e9e")
    d.panel(114.5, 3, "c")
    # Contributions to A from each source by path length, before discounting.
    col = np.eye(5)[:, 0]
    for i, x in enumerate((122, 137, 152)):
        col = W @ col
        d.text(x+5.35, 9.6, [r"$W e_A$", r"$W^2 e_A$", r"$W^3 e_A$"][i], 10)
        array(d, x, 14.4, [f"{v:g}" for v in col], 10.7, 6.6, 10.8,
              labels=labels if i == 0 else None, code={(j, 0):CLAY for j in range(5) if col[j] > 0})
    d.panel(.4, 56, "d")
    # For every recipient, show exactly the transformation described by the equation.
    direct, two, three = [np.linalg.matrix_power(W, k).sum(axis=0) for k in (1, 2, 3)]
    total = direct + .5*two + .25*three
    assert np.allclose(total, W.T @ (1+.5*total))
    for x, title, vals in zip([19, 60, 101, 143],
                              ["One link", "Two links", "Three links", "Total credit"],
                              [direct, two, three, total]):
        d.text(x+6.5, 58, title)
        array(d, x, 64, [f"{z:g}" for z in vals], 13, 6.4, 11,
              labels=labels if x == 19 else None, code={(0, 0):SEA})
    for x, op in [(45, r"$+\ \frac{1}{2}$"), (86, r"$+\ \frac{1}{4}$"), (129, "$=$")]:
        d.text(x, 80, op, 16)
    return d


def scoring():
    """Pair an empirical correlation matrix with a numerical score calculation."""
    aux = data("figure_data")
    d = Drawing(95)
    d.panel(.4, 3, "a")
    d.text(56.7, 3.25, "Component correlations")
    rho = np.asarray(aux["spearman"])
    labels = [f"{i+1}  {s}" for i, s in enumerate(aux["components"])]
    cmap = LinearSegmentedColormap.from_list("spearman", [
        (0, NAVY), (.28, BLUE), (.5, "white"), (.65, "#fcd8b9"), (.82, CLAY), (1, "#6e342a")])
    fills = [[cmap((v+1)/2) for v in row] for row in rho]
    matrix(d, 25.4, 14.1, [[""]*8]*8, 7.8, rows=labels, cols=range(1, 9),
           fills=fills, fs=9.6, grid="#9b9b9b")
    outline(d, 25.4+7*7.8, 14.1+7.8, 7.8, 7.8, INK, 1.13)
    d.text(83.9, 25.8, ".96", 9.4, "white")
    d.line((25.4, 45.3), (87.8, 45.3), lw=.86, z=6)
    d.line((56.6, 14.1), (56.6, 76.5), lw=.86, z=6)
    d.text(31, 84.15, r"$\rho$", 12.4)
    color_scale(d, 36, 83, 48, [(0, "−1"), (.25, "−0.5"), (.5, "0"), (.75, "0.5"), (1, "1")], cmap)
    d.panel(92.8, 3, "b")
    d.text(110, 4, "Percentile")
    d.text(148, 4, "Weights")
    weights = np.array([[.2,0],[.35,0],[.35,0],[.1,0],[0,.3],[0,.3],[0,.2],[0,.2]])
    values = [.8,.6,.8,.6,.7,.8,.5,.9]
    for j in range(8):
        d.text(96.9, 15+(j+.5)*6.55, str(j+1), 9.6, GREY)
    array(d, 101.4, 15, [f"{v:.2f}" for v in values], 16.2, 6.55,
          code={(j,0): SEA if j < 4 else BLUE for j in range(8)})
    d.text(120.2, 14.7, r"$\mathsf{T}$", 9.3)
    d.text(123.5, 41, r"$\times$", 14.6)
    for x, t in [(137.1, "A"), (154.5, "F")]:
        d.text(x, 10.7, t, 10.1)
    array(d, 128.7, 15, [[f"{v:.2f}" if v else "0" for v in r] for r in weights],
          17.2, 6.55, 10.3, code={(j, j//4): SEA if j < 4 else BLUE for j in range(8)})
    d.line((109.5, 67.4), (109.5, 71.2), (145.9, 71.2), (145.9, 67.4), color=GREY)
    d.arrow((127.7, 71.2), (127.7, 75.2), color=GREY)
    a, f = np.array(values) @ weights
    matrix(d, 109.7, 75.6, [[f"{a:.2f}", f"{f:.2f}"]], 18, 6.6, fills=[[SEA,BLUE]])
    d.text(128, 89.3, rf"$S=({a:.2f}+{f:.2f})/2={.5*(a+f):.2f}$", 11.4)
    return d


def retrieval():
    """Walk through reciprocal ranks and a personalized walk on six vertices."""
    d = Drawing(102)
    d.panel(.5, 3, "a")
    lex, semantic = np.array([1,3,2,4]), np.array([4,1,2,3])
    pair = np.column_stack((lex, semantic))
    scores = (1/(60+pair)).sum(axis=1)
    order = np.argsort(-scores)
    d.text(24, 3.5, "Text ranks")
    matrix(d, 9, 14, pair, 15, 6.5, cols=["BM25+", "SVD"], rows="ABCD", fs=10.1)
    outline(d, 9, 20.5, 30, 6.5, GREEN)
    d.text(51.3, 20.8, r"$\frac{1}{60+r}$", 13)
    d.arrow((40.5, 27), (62, 27))
    d.text(81.5, 8.6, "Reciprocal ranks")
    array(d, 64, 14, [[rf"1/{u+60}", rf"1/{v+60}"] for u, v in pair],
          17.5, 6.5, 10.8, code={(1,0): SEA, (1,1): SEA})
    d.text(108.1, 21.8, "Sum", 10.2)
    d.arrow((100.5, 27), (115.5, 27))
    d.text(130, 8.6, r"$u_i$", 12.5)
    array(d, 117, 14, [f"{s:.6f}" for s in scores], 25.4, 6.5, 10.2, code={(1,0):SEA})
    d.text(159.5, 8.6, "Order", 10.3)
    for j, i in enumerate(order):
        d.line((143, 17.25+i*6.5), (153.5, 17.25+j*6.5), color=GREEN if i == 1 else GREY,
               lw=1.32 if i == 1 else .58)
    matrix(d, 154, 14, [["ABCD"[i]] for i in order], 10.8, 6.5,
           fills=[[SEA], ["white"], ["white"], ["white"]])

    d.panel(.5, 47.5, "b")
    points = dict(B=(10, 59), C=(10, 75), A=(10, 91),
                  X=(34, 67), Y=(34, 91), Z=(56, 79))
    d.text(10, 51.6, "Start")
    d.text(45, 51.6, "References")
    names = list(points)
    # The rightmost vertex has no outgoing references. Walkers there return to the seeds.
    restart = np.array([1/3]*3 + [0]*3)
    trans = np.zeros((6,6))
    for v, u in ["BX","CX","AY","XZ","YZ"]:
        edge(d, points[v], points[u], radius=2.45)
        trans[names.index(v), names.index(u)] = 1
    trans[-1] = restart
    for v, (x, y) in points.items():
        d.dot(x, y, 2.45, SEA if v in "BCA" else {"X":CLAY, "Y":BLUE, "Z":"white"}[v], INK, lw=.72)
        if v in "ABC":
            d.text(x-5.3, y, v)
        else:
            d.text(x, y+5.55, v)
    d.panel(64, 47.5, "c")
    ax = d.axes(81.4, 49.2, 81.6, 39.5)
    track = [restart]
    for _ in range(30):
        track.append(.85*(track[-1] @ trans) + .15*restart)
    track = np.array(track)
    assert np.allclose(track.sum(axis=1), 1)
    for j, (fc, ec, m, label) in enumerate([(CLAY, BROWN, "o", "X"), (BLUE, NAVY, "s", "Y"),
                                            (PAPER, GREY, "^", "Z")]):
        series(ax, range(31), track[:, j+3], fc, ec, m, label, size=3.25, lw=1.08)
    ax.set(xlim=(-.4, 30.5), ylim=(-.035, .8), xticks=[0, 5, 10, 15, 20, 25, 30],
           yticks=[0, .2, .4, .6, .8], xlabel="Iteration", ylabel="Probability")
    pointer(ax, "0.7225", (2, .7225), (10, .695), .18)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5, handlelength=1.8, handletextpad=.55,
              ncol=3, columnspacing=.8)
    return d


def blend():
    """Normalize within a draft and illustrate the change in order at a crossover."""
    d = Drawing(99)
    d.panel(.4, 3.1, "a")
    raw = np.array([[1,7], [4,3], [2,1], [0,0]])
    z = raw.astype(float)
    z[:,1] = np.log1p(z[:,1])
    scaled = (z-z.min(axis=0))/np.ptp(z, axis=0)
    scores = scaled @ [.25, .75]
    d.text(22, 3.4, "Raw scores")
    matrix(d, 10, 14.1, raw, 12.2, 6.25, rows="ABCD", cols=[r"$L_i$",r"$h_i$"])
    outline(d, 10, 14.1, 24.4, 6.25, GREEN)
    d.text(50.65, 18.3, r"$\log(1+h_i)$" + "\nthen rescale", 9.65)
    d.arrow((36, 26.6), (65, 26.6))
    d.text(82.8, 3.25, "Scaled scores")
    matrix(d, 67, 14.1, [[f"{x:.2f}", f"{y:.2f}"] for x,y in scaled], 15.6, 6.25,
           cols=["Model", "Anchors"], scale=.71*scaled, grid="#888888", fs=9.8)
    outline(d, 67, 14.1, 31.2, 6.25, GREEN)
    d.text(103.6, 26.6, r"$\times$", 15)
    array(d, 109, 19.3, ["0.25","0.75"], 14, 7.3, 11.1)
    d.text(116, 10.6, "Weight", 10)
    d.text(128.1, 26.6, r"$=$", 15)
    d.text(144.6, 10.3, r"$H_i$", 12)
    array(d, 134, 14.1, [f"{v:.4f}" for v in scores], 21.3, 6.25, 10.6, code={(0,0):SEA})
    for i in range(4):
        d.text(160, 17.2+i*6.25, "ABCD"[i], 10)
    d.panel(.5, 45.5, "b")
    ax = d.axes(15, 47.2, 55.4, 38)
    ax.set(xlim=(-.08, 1.1), ylim=(-.09, 1.13), xticks=[0,.5,1], yticks=[0,.5,1],
           xlabel="Scaled model score", ylabel="Scaled support")
    for i, ((x,y), (u,v), (fc,ec)) in enumerate(zip(
            scaled, [(.35,1.04), (.98,.84), (.59,.415), (.09,.09)],
            [(SEA,GREEN),(CLAY,BROWN),(BLUE,NAVY),(PAPER,GREY)])):
        t = np.array([-.1,1.1])
        ax.plot(t,(scores[i]-.25*t)/.75, color=ec, lw=.9, dashes=(3,2))
        mark(ax, x, y, fc, ec, size=6.4)
        ax.text(u,v,"ABCD"[i], ha="center", va="center", fontsize=10)
    pointer(ax, r"$H=0.375$", (.2, (.375-.05)/.75), (.30,.65), .3, size=10.7)
    d.panel(81.2,45.5,"c")
    ax = d.axes(96.8,47.2,65.1,38)
    ax.set(xlim=(-.03,1.04),ylim=(-.085,1.115),xticks=[0,.25,.5,.75,1],yticks=[0,.5,1],
           xlabel=r"Model weight $\alpha$",ylabel="Combined score")
    guides(ax,.25)
    for i, ((x,y), (fc,ec,m)) in enumerate(zip(scaled, [(SEA,GREEN,"o"),(CLAY,BROWN,"s"),
                                                        (BLUE,NAVY,"^"),(PAPER,GREY,"D")])):
        ax.plot([0,1], [y,x], color=fc, lw=1.98)
        mark(ax, [.25], [scores[i]], fc,ec,m,size=4.55)
        ax.text([.88,.93,.92,.92][i], [.26,.85,.59,.105][i], "ABCD"[i], fontsize=10.4, va="center")
    pointer(ax, r"$\alpha=4/13$", (4/13,10/13), (.53,1.015), .32, size=10.4)
    return d


def topic():
    """Five illustrative papers. The lexical search returns three positive matches."""
    d = Drawing(104)
    keys = "ABCDE"
    # B and E do not match a query term. Their semantic ranks still contribute.
    lexical = np.array([1,0,2,3,0])
    semantic = np.array([2,1,3,5,4])
    incoming = np.array([0,15,3,7,255])
    rrf = 1/(60+semantic) + (lexical>0)/(60+lexical)
    r = rrf/rrf.max()
    log = np.log1p(incoming)
    imp = (log-log.min())/np.ptp(log)
    total = r+imp
    text_order, final_order = np.argsort(-r), np.argsort(-total)
    d.panel(.5,3,"a")
    for x, label in [(20,"Text ranks"), (67,"Relevance"), (110,"Citations"), (149,"Score")]:
        d.text(x,3,label,10.5)
    rows = [[a or "–", b] for a,b in zip(lexical, semantic)]
    matrix(d, 8, 14.4, rows, 13.9, 6.25, rows=keys, cols=["BM25", "MiniLM"], fs=9.6)
    d.arrow((37.3,30), (47.2,30))
    matrix(d, 48.4, 14.4, [[f"{u:.4f}",f"{v:.3f}"] for u,v in zip(rrf,r)], 18.5, 6.25,
           cols=[r"$u_i$",r"$R_i$"], fs=9.7)
    matrix(d, 93, 14.4, [[c,f"{v:.3f}"] for c,v in zip(incoming,imp)], 16.4, 6.25,
           cols=[r"$c_i$",r"$I_i$"], fs=9.7)
    d.text(89,30,"$+$",14.4)
    d.text(131.3,30,"$=$",14.4)
    matrix(d,137.6,14.4,[[f"{s:.3f}"] for s in total],22.4,6.25,scale=(total/2).reshape(-1,1),
           cols=[r"$R_i+I_i$"],fs=10)
    for x,w in [(8,27.8),(48.4,37),(93,32.8),(137.6,22.4)]:
        outline(d,x,39.4,w,6.25,GREEN,1.1)

    d.panel(.4,51.3,"b")
    ax = d.axes(14.2,55.5,56.3,36.4)
    xs = np.linspace(0,260,501)
    ax.plot(xs,np.log1p(xs)/np.log(256), lw=1.95,color=SEA)
    mark(ax,incoming,imp,CLAY,BROWN)
    mark(ax,255,1,SEA,GREEN,size=6.4)
    ax.set(xlim=(-8,270),ylim=(-.07,1.1),xticks=[0,64,128,192,255],yticks=[0,.25,.5,.75,1],
           xlabel=r"Incoming citations $c_i$", ylabel=r"Importance $I_i$")
    pointer(ax,"B", (15,.5), (76,.39), -.28)
    ax.text(239,.82,"E",ha="center", fontsize=10.5)
    d.panel(79.5,51.3,"c")
    d.text(102.8,54.8,"Text only")
    d.text(146,54.8,"Text and citations")
    for j,i in enumerate(text_order):
        y = 62.3+8.6*j
        yy = 62.3+8.6*int(np.flatnonzero(final_order == i)[0])
        fc = SEA if i==4 else "white"
        d.line((108.3,y),(135.7,yy), color=GREEN if i==4 else GREY, lw=1.35 if i==4 else .68)
        for x, v in [(106.3,y),(137.7,yy)]:
            d.dot(x,v,1.88,fc,INK,.73)
        d.text(101,y,keys[i])
        d.text(143,yy,keys[i])
        d.text(95.8,y,f"{r[i]:.3f}",9.6,SUBTLE,ha="right")
        d.text(148,yy,f"{total[i]:.3f}",9.6,SUBTLE,ha="left")
    return d


def matching():
    """Show how one augmenting path changes two previously assigned papers."""
    d = Drawing(88)
    rows, cols = ["1","2","3","4"], list("ABCD")
    paths = {(0,0),(0,1),(1,1),(1,2),(2,0),(3,2)}
    stages = [({(0,0),(1,1)},2), ({(0,1),(1,2),(2,0)},3), ({(0,1),(1,2),(2,0)},4)]
    for k, (chosen, available) in enumerate(stages):
        x = 6 + k*55
        d.panel(x-5,3,"abc"[k])
        d.text(x+6,4, "Paper", 10.1)
        d.text(x+34,4, "Section", 10.1)
        for i,j in sorted(paths):
            if i >= available:
                continue
            a,b = (x+6,12+9*i),(x+34,12+9*j)
            if (i,j) in chosen:
                edge(d,a,b,GREEN,1.5,2.03,False)
            else:
                edge(d,a,b,GREY,.64,2.03,False,(0,(2.2,1.6)))
        for j in range(4):
            yy = 12+9*j
            used = any(v == j for u,v in chosen)
            active = any(u == j for u,v in chosen)
            unused = j >= available
            d.dot(x+6,yy,2.03,SEA if active else "white",SILVER if unused else INK,.74)
            d.dot(x+34,yy,2.03,SEA if used else "white",INK,.74)
            d.text(x+.9,yy,rows[j],10,SILVER if unused else INK)
            d.text(x+39.2,yy,cols[j],10)
        d.panel(x-5,47.4,"def"[k])
        step = 6.85
        hits = [[(i,j) in paths and i < available for j in range(4)] for i in range(4)]
        vals = [["" if i>=available else int(hits[i][j]) for j in range(4)] for i in range(4)]
        fc = [[SEA if (i,j) in chosen else "#e7e9e9" if i>=available else "white"
               for j in range(4)] for i in range(4)]
        matrix(d, x+6.3,52,vals,step,rows=rows,cols=cols,fills=fc,fs=9.7,grid="#979797")
        for i,j in chosen:
            outline(d,x+6.3+j*step,52+i*step,step,step,GREEN,.98)
        d.text(x+20,84.2,rf"$|M|={len(chosen)}$",11.5)
    return d


def overview():
    """Trace the same five papers using counts, one anchor and a topic score."""
    d = Drawing(83)
    keys = "ABCDE"
    links = ["BA", "CA", "DB", "DC", "EB", "ED"]
    pos = {"A": (15, 60), "B": (4.9, 43), "C": (25, 46),
           "D": (25, 31), "E": (13, 18.6)}
    adj = np.array([[int(i+j in links) for j in keys] for i in keys])
    d.text(15.4, 10.6, "Citations")
    for i, j in links:
        edge(d, pos[i], pos[j], radius=2.56)
    for i, (x,y) in pos.items():
        d.dot(x, y, 2.56, CLAY if i == "E" else "white")
        d.text(x, y, i, 9.4)
    d.text(15.1, 68.4, "Papers A–E", 10.1)
    d.text(156.1, 5.1, "Top two", 10.1)
    counts = adj.sum(axis=0)
    masked = adj.copy()
    masked[-1] = 0
    rel = np.array([.9,.2,1,.4,.1])
    imp = np.log1p(counts) / np.log1p(counts.max())
    mids = [13.9, 41.5, 69.1]
    d.line((29.6, mids[1]), (35, mids[1]))
    d.line((35, mids[0]), (35, mids[2]))
    d.dot(35, mids[1], .7, INK, lw=0)
    for k, (mid, scores, fc, ec) in enumerate(zip(
            mids, (counts, masked[3], rel+imp), (SEA, CLAY, BLUE), (GREEN, BROWN, NAVY))):
        d.panel(35.75, mid-9.9, "abc"[k])
        d.box(42, mid-12.65, 97.4, 25.3, fc, ec, lw=.75, r=2.35)
        d.arrow((35, mid), (42, mid))
        if k < 2:
            arr = (adj, masked)[k]
            fills = [[GREY if a else "white" for a in row] for row in arr]
            if k == 1:
                fills[-1] = [PAPER]*5
                for row in fills:
                    row[-1] = PAPER
            step = 3.34
            matrix(d, 47.8, mid-7.1, [[""]*5]*5, step, fills=fills,
                   fs=8.4, rows=keys, cols=keys, grid="#929292")
            if k:
                outline(d, 47.8, mid-7.1+3*step, 5*step, step, BROWN, 1.1)
            d.arrow((66.3, mid+1.15), (92.5, mid+1.15))
            d.text(79.4, mid-3.2, ["Sum columns", "Read row D"][k], 9.9)
            matrix(d, 94.5, mid-1.5, [[str(v) for v in scores[:4]] + ["–" if k else "0"]],
                   8, 5.5, cols=keys, fs=10)
            d.text(114.5, mid+8.2, ["Citation counts", "References of D"][k], 10)
        else:
            for x, label, values in [(46.35, "Text relevance", rel), (94.5, "Citation importance", imp)]:
                matrix(d, x, mid-1.5, [[f"{v:.2f}" for v in values]],
                       8, 5.5, cols=keys, fs=9.35)
                d.text(x+20, mid+8.2, label, 10)
            d.text(90.45, mid+1.25, "$+$", 14.5)
        d.arrow((139.4, mid), (146.6, mid))
        best = np.argsort(-scores, kind="stable")[:2]
        matrix(d, 148, mid-2.9, [[keys[v] for v in best]], 8, 5.8, fs=10.5)
    return d
