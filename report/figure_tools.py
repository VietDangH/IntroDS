"""Common plotting primitives. Distances on the drawing surface are millimetres."""
from pathlib import Path
import json
import csv
import matplotlib.pyplot as plt
import numpy as np
from report_art import GREY, INK, SUBTLE, SILVER, WARM

HERE = Path(__file__).resolve().parent


def data(name):
    return json.loads((HERE.parent / "results" / (name + ".json")).read_text(encoding="utf8"))


def records(name):
    with (HERE.parent / "results" / "foundation" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def publish(d, name):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    d.fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    path = folder / (name + ".svg")
    d.fig.savefig(path, metadata={"Date": None})
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")
    plt.close(d.fig)


def pointer(ax, label, target, at, rad=.2, ha="center", size=10):
    ax.annotate(label, xy=target, xytext=at, ha=ha, va="center", fontsize=size, linespacing=1.04,
                arrowprops=dict(arrowstyle="-|>", lw=.7, mutation_scale=8, shrinkA=1.8,
                                shrinkB=3.6, color=GREY, connectionstyle=f"arc3,rad={rad}"))


def edge(d, a, b, color=INK, lw=.76, radius=2.2, directed=True, dash="-"):
    a, b = np.array(a), np.array(b)
    t = (b-a) / np.linalg.norm(b-a)
    p, q = a + radius*t, b - radius*t
    if directed:
        d.arrow(p, q, color=color, lw=lw, length=1.78, width=1.13)
    else:
        d.line(p, q, color=color, lw=lw, ls=dash)


def matrix(d, x, y, values, dx, dy=None, *, fills=None, rows=None, cols=None,
           fs=10.1, scale=None, grid=GREY, axes_color=INK, ink=None):
    """Print a matrix and its marginal labels. No repeated interior outlines."""
    dy = dy or dx
    r, c = np.shape(values)
    if scale is not None:
        fills = [[WARM(float(v)) for v in row] for row in scale]
    d.matrix(x, y, r, c, dx, dy, colors=fills, grid=grid, linewidth=.45, outer=.74)
    for i in range(r):
        if rows is not None:
            d.text(x-1.7, y+(i+.5)*dy, rows[i], fs, axes_color, ha="right")
        for j in range(c):
            txt = values[i][j]
            if txt is not None and str(txt):
                color = "white" if scale is not None and scale[i][j] > .53 else INK
                if ink is not None:
                    color = ink[i][j]
                d.text(x+(j+.5)*dx, y+(i+.5)*dy, str(txt), fs, color)
    if cols is not None:
        for j, col in enumerate(cols):
            d.text(x+(j+.5)*dx, y-3.25, col, fs, axes_color)


def bracket(d, x, y, w, h):
    for xx, side in [(x, 1), (x+w, -1)]:
        d.line((xx+side*1.4, y), (xx, y), (xx, y+h), (xx+side*1.4, y+h), lw=.75)


def array(d, x, y, a, dx, dy=5.6, fs=10.8, *, labels=None, code=None):
    """Bracketed number array with optional color highlights."""
    a = np.array(a, dtype=object)
    if a.ndim == 1:
        a = a[:, None]
    r, c = a.shape
    bracket(d, x, y, dx*c, dy*r)
    for i in range(r):
        if labels is not None:
            d.text(x-1.8, y+(i+.5)*dy, labels[i], 9.8, SUBTLE, ha="right")
        for j in range(c):
            val = str(a[i, j])
            if code and (i, j) in code:
                d.box(x+(j+.05)*dx, y+(i+.055)*dy, .9*dx, .89*dy, code[i,j], "none", lw=0)
            d.text(x+(j+.5)*dx, y+(i+.5)*dy, f"$ {val} $", fs)


def color_scale(d, x, y, w, ticks, mapper=WARM):
    for j in range(160):
        d.box(x+j*w/160, y, min(w/160+.15, w*(1-j/160)), 2.45, mapper(j/159), "none", 0)
    d.box(x, y, w, 2.45, "none", GREY, .53, z=4)
    for fraction, label in ticks:
        d.line((x+w*fraction, y+2.45), (x+w*fraction, y+3.5), color=GREY, lw=.6)
        d.text(x+w*fraction, y+5.9, label, 9.4, SUBTLE)


def outline(d, x, y, w, h, color, lw=1.22):
    d.box(x, y, w, h, "none", color, lw, z=6)


def mark(ax, x, y, fc, ec, marker="o", size=5.5):
    ax.plot(x, y, linestyle="none", marker=marker, ms=size, mfc=fc, mec=ec, mew=.69, zorder=5)


def stems(ax, x, y, fill, border, ms=4.1):
    ax.vlines(x, 0, y, color=border, lw=.86, zorder=2)
    mark(ax, x, y, fill, border, size=ms)
