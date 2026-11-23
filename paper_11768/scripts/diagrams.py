"""Figure 1 of the paper, the method overview, written to paper_11768/figures/ as vector PDF. Reads no results.

    python paper_11768/scripts/diagrams.py        (make_figures.py also runs it)

The figure is drawn 5.5 in wide, the ICLR text width. The ACL report includes it at 0.86 of its 6.3 in text width,
close to that size, so the font sizes stay about as designed.
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.mathtext import MathTextParser  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
WIDTH = 5.5  # ICLR \textwidth in inches

# Each entity keeps one colour: AST memory blue, LLM orange, success green. Dead ends are a dark neutral, not red:
# red/green fails the colour-vision check and red sits too close to the LLM orange. Dark-vs-light also survives
# greyscale printing, and every status carries a glyph.
AST, LLM, GOOD = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, RULE, BAND = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#f6f5f2"
DEAD = INK2

FS_TITLE, FS_BODY, FS_SMALL = 7.2, 6.5, 6.0  # points, at final size
LW = 0.7

_installed = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in _installed), "DejaVu Sans")
if SANS == "DejaVu Sans":
    print("Warning: no Arial-compatible font found; text may overflow boxes laid out for Arial metrics.")

# Applied only while drawing, on top of matplotlib's defaults, so that importing this module changes no other figure.
RC = {
    "font.family": "sans-serif", "font.sans-serif": [SANS],
    "mathtext.fontset": "stix",             # Times-like maths, matching the body text
    "pdf.fonttype": 42,                     # embed TrueType: many venues reject Type 3 fonts
}


# ---------------------------------------------------------------- primitives (all units are inches)
def tint(color: str, amount: float) -> tuple:
    """`color` mixed into white. Solid rather than alpha, so PDFs stay flat."""
    return tuple(1 - amount * (1 - np.array(to_rgb(color))))


def canvas(w: float, h: float):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    return fig, ax


def rbox(ax, x, y, w, h, fc="white", ec=RULE, lw=LW, r=0.04, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def text(ax, x, y, s, size=FS_BODY, color=INK, weight="normal", ha="center", z=6):
    """Text centred on y, one line at a time on explicit baselines.

    Matplotlib's va="center" centres the ink, so neighbouring labels with and without descenders
    ("Select", "Expand") sit at different heights. Fixed baselines keep every row aligned.
    """
    lines = s.split("\n")
    step = 1.24 * size / 72
    first = y + (len(lines) - 1) * step / 2 - 0.35 * size / 72
    for i, line in enumerate(lines):
        ax.text(x, first - i * step, line, fontsize=size, color=color, fontweight=weight, ha=ha,
                va="baseline", zorder=z)


def _corner_path(pts: list, r: float) -> MPath:
    """Polyline with its corners rounded to radius r."""
    pts = [np.array(p, float) for p in pts]
    verts, codes = [pts[0]], [MPath.MOVETO]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        ra = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(c - b) / 2)
        verts += [b + ra * (a - b) / np.linalg.norm(a - b), b, b + ra * (c - b) / np.linalg.norm(c - b)]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    return MPath(verts + [pts[-1]], codes + [MPath.LINETO])


def wire(ax, pts, color=INK2, lw=LW, z=3):
    ax.add_patch(PathPatch(_corner_path(pts, r=0.05), fc="none", ec=color, lw=lw, capstyle="butt", zorder=z))


def arrow(ax, pts, color=INK2, lw=LW, head=0.062, z=3):
    """Polyline ending in a filled arrowhead whose tip is exactly the last point."""
    tip, prev = np.array(pts[-1], float), np.array(pts[-2], float)
    d = (tip - prev) / np.linalg.norm(tip - prev)
    base = tip - head * d
    wire(ax, list(pts[:-1]) + [tuple(base + 0.01 * d)], color, lw, z)
    n = np.array([-d[1], d[0]]) * head * 0.38
    ax.add_patch(Polygon([tip, base + n, base - n], closed=True, fc=color, ec="none", zorder=z))


def check(ax, x, y, s, lw=0.9, z=7):
    ax.add_line(Line2D([x - s, x - 0.25 * s, x + s], [y, y - 0.7 * s, y + 0.75 * s], color="white", lw=lw,
                       solid_capstyle="round", solid_joinstyle="round", zorder=z))


def cross(ax, x, y, s, lw=0.9, z=7):
    for sign in (1, -1):
        ax.add_line(Line2D([x - s, x + s], [y - sign * s, y + sign * s], color="white", lw=lw,
                           solid_capstyle="round", zorder=z))


def status_dot(ax, x, y, status, r=0.05):
    """Concrete search node: success below (aqua, tick), verified dead (dark, cross), unlabelled (hollow)."""
    if status == "open":
        ax.add_patch(Circle((x, y), r, fc="white", ec=MUTED, lw=LW, zorder=5))
        return
    ax.add_patch(Circle((x, y), r, fc=GOOD if status == "pos" else DEAD, ec="none", zorder=5))
    (check if status == "pos" else cross)(ax, x, y, r * 0.5, lw=0.7, z=6)


def legend(ax, fig, items, y):
    """Draw (painter, label) pairs in one row, centred on the figure."""
    renderer = fig.canvas.get_renderer()
    widths = []
    for _, label in items:
        probe = ax.text(0, 0, label, fontsize=FS_SMALL)
        widths.append(probe.get_window_extent(renderer).width / fig.dpi)
        probe.remove()
    icon, gap = 0.2, 0.17
    total = sum(widths) + len(items) * icon + gap * (len(items) - 1)
    cur = (fig.get_figwidth() - total) / 2
    for (paint, label), wd in zip(items, widths):
        paint(ax, cur + 0.08, y)
        text(ax, cur + icon, y, label, FS_SMALL, INK2, ha="left")
        cur += icon + wd + gap


def swatch(color):
    return lambda ax, x, y: rbox(ax, x - 0.07, y - 0.045, 0.14, 0.09, fc=tint(color, 0.14), ec=color, r=0.02, z=5)


def dot(status):
    return lambda ax, x, y: status_dot(ax, x, y, status, r=0.048)


def band(ax, y, h, title):
    rbox(ax, 0.01, y, WIDTH - 0.02, h, fc=BAND, ec="none", r=0.06, z=0)
    text(ax, 0.1, y + h - 0.095, title, FS_BODY, INK2, weight="bold", ha="left")


def block_title(ax, x, y, number, title):
    ax.add_patch(Circle((x + 0.065, y), 0.065, fc=INK2, ec="none", zorder=6))
    text(ax, x + 0.065, y, str(number), FS_SMALL, "white", weight="bold", z=7)
    text(ax, x + 0.17, y, title, FS_TITLE, weight="bold", ha="left")


def mini_tree(ax, x, y, w, h, tree):
    """Top-down mini search tree of (status, children) pairs, filling the box (x, y, w, h)."""
    placed, leaves = [], [0]

    def place(node, depth):
        status, children = node
        kids = [place(c, depth + 1) for c in children]
        if kids:
            along = sum(placed[k][1] for k in kids) / len(kids)
        else:
            along = leaves[0]
            leaves[0] += 1
        placed.append((status, along, depth, kids))
        return len(placed) - 1

    place(tree, 0)
    depth_max = max(p[2] for p in placed)
    xy = [(x + w * (p[1] + 0.5) / leaves[0], y + h - h * p[2] / depth_max) for p in placed]
    for (status, _, _, kids), pt in zip(placed, xy):
        for k in kids:
            wire(ax, [pt, xy[k]], RULE, LW, z=4)
        status_dot(ax, *pt, status)


# ---------------------------------------------------------------- relation-graph glyph
ROLE_ORDER = {"divT": 0, "ltT": 1}
ROLE_STYLE = {"divT": (AST, AST), "ltT": ("white", AST)}
EDGE_STYLE = {"mkdiv": dict(color=INK2, lw=0.75), "eq": dict(color=INK2, lw=0.75, ls=(0, (2, 1.4))),
              "closes": dict(color=INK, lw=1.7)}


def graph_glyph(ax, cx, cy, g, radius, node_r):
    """Draw a relation graph: fill encodes the vertex role, stroke encodes the edge relation."""
    order = sorted(g.nodes, key=lambda v: (ROLE_ORDER[g.nodes[v]["label"]], v))
    pos = {}
    for i, v in enumerate(order):
        angle = math.radians(90 - 360 * i / len(order))
        pos[v] = np.array([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
    for u, v, data in g.edges(data=True):
        ax.add_line(Line2D(*zip(pos[u], pos[v]), zorder=4, solid_capstyle="butt", **EDGE_STYLE[data["label"]]))
    for v in order:
        fc, ec = ROLE_STYLE[g.nodes[v]["label"]]
        ax.add_patch(Circle(pos[v], node_r, fc=fc, ec=ec, lw=0.7, zorder=5))


def demo_graph() -> nx.Graph:
    """A generic relation graph for the overview figure, which is not tied to any one domain."""
    g = nx.Graph()
    g.add_nodes_from([(0, {"label": "divT"}), (1, {"label": "divT"}), (2, {"label": "ltT"})])
    g.add_edges_from([(0, 1, {"label": "closes"}), (0, 2, {"label": "mkdiv"}), (1, 2, {"label": "eq"})])
    return g


# ---------------------------------------------------------------- figure 1: overview
def method_overview():
    fig, ax = canvas(WIDTH, 3.42)
    band(ax, 1.43, 1.99, "Offline, once per domain")
    band(ax, 0.17, 1.2, "Online, on each new task")

    # 1. search trees
    x1, w1, y0, y1 = 0.09, 1.26, 1.51, 3.17
    rbox(ax, x1, y0, w1, y1 - y0)
    block_title(ax, x1 + 0.07, y1 - 0.13, 1, "Collect search trees")
    mini_tree(ax, x1 + 0.14, y0 + 0.5, w1 - 0.28, 0.82,
              ("pos", [("neg", [("neg", []), ("neg", [])]), ("pos", [("pos", []), ("open", [])]), ("open", [])]))
    text(ax, x1 + w1 / 2, y0 + 0.235,
         "Cold LATS on source tasks.\nLabels come from the tree:\nsuccess below, verified dead", FS_SMALL, INK2)

    # 2. lifting rules: hand-written, or synthesized by an LLM (the one offline stage that may use the LLM)
    x2, w2 = 1.78, 1.96
    y2 = y1 - 0.74
    rbox(ax, x2, y2, w2, 0.74, fc=tint(LLM, 0.11), ec=LLM)
    block_title(ax, x2 + 0.07, y1 - 0.13, 2, "Write lifting rules")
    text(ax, x2 + w2 / 2, y2 + 0.27, "Hand-written, or written by an LLM from the\nenvironment description as code, keeping "
         "the\nrules that best predict the tree labels.", FS_SMALL, INK2)

    # 3. lifting
    rbox(ax, x2, y0, w2, 0.72)
    block_title(ax, x2 + 0.07, y0 + 0.59, 3, "Lift every labelled node")
    yc = y0 + 0.285
    px = [x2 + 0.3, x2 + 0.98, x2 + 1.66]
    status_dot(ax, px[0], yc + 0.03, "pos", r=0.065)
    graph_glyph(ax, px[1], yc + 0.02, demo_graph(), 0.1, 0.035)
    rbox(ax, px[2] - 0.2, yc - 0.045, 0.4, 0.15, fc=tint(AST, 0.14), ec=AST, r=0.03, z=4)
    text(ax, px[2], yc + 0.03, r"$\phi_\ell(s,\tau)$", FS_BODY)
    for a, b in ((px[0] + 0.1, px[1] - 0.18), (px[1] + 0.18, px[2] - 0.24)):
        arrow(ax, [(a, yc + 0.03), (b, yc + 0.03)])
    for x, label in zip(px, ("state", "relation graph", "WL keys")):
        text(ax, x, yc - 0.15, label, FS_SMALL, INK2)

    # 4. memory
    x4 = 4.15
    rbox(ax, x4, y0, w1, y1 - y0, fc=tint(AST, 0.08), ec=AST)
    block_title(ax, x4 + 0.07, y1 - 0.13, 4, "AST memory")
    bx = [x4 + 0.24, x4 + 0.63, x4 + 1.02]
    by = [y0 + 0.62, y0 + 0.97, y0 + 1.32]
    half = 0.075
    arrow(ax, [(bx[0], by[1] + half), (bx[0], by[2]), (bx[1] - half, by[2])], color=AST, head=0.05, z=4)
    arrow(ax, [(bx[0], by[1] - half), (bx[0], by[0]), (bx[1] - half, by[0])], color=AST, head=0.05, z=4)
    arrow(ax, [(bx[1] + half, by[2]), (bx[2] - half, by[2])], color=AST, head=0.05, z=4)
    arrow(ax, [(bx[1] + half, by[0]), (bx[2] - half, by[0])], color=AST, head=0.05, z=4)
    for x, y, dead in ((bx[0], by[1], False), (bx[1], by[2], False), (bx[1], by[0], False),
                       (bx[2], by[2], True), (bx[2], by[0], False)):
        rbox(ax, x - half, y - half, 2 * half, 2 * half, fc=DEAD if dead else "white", ec=DEAD if dead else AST,
             r=0.03, lw=0.8, z=5)
        if dead:
            cross(ax, x, y, 0.035, lw=0.9)
    text(ax, x4 + w1 / 2, y0 + 0.235, "pos/neg counts per abstract\nkey, at every level of the\nchain; dead-end skeletons",
         FS_SMALL, INK2)

    # offline data flow
    ymid2, ymid3 = y2 + 0.37, y0 + 0.31
    xgap = (x1 + w1 + x2) / 2
    arrow(ax, [(x1 + w1, ymid2), (x2, ymid2)])
    text(ax, xgap, ymid2 + 0.075, "labels", FS_SMALL, INK2)
    arrow(ax, [(x1 + w1, ymid3), (x2, ymid3)])
    text(ax, xgap, ymid3 + 0.075, "trees", FS_SMALL, INK2)
    xr = x2 + w2 / 2
    arrow(ax, [(xr, y2), (xr, y0 + 0.72)], color=LLM, lw=1.0)
    text(ax, xr + 0.06, (y2 + y0 + 0.72) / 2, r"rules $\mathcal{R}$", FS_SMALL, INK2, ha="left")
    arrow(ax, [(x2 + w2, ymid3), (x4, ymid3)])
    text(ax, (x2 + w2 + x4) / 2, ymid3 + 0.075, "counts", FS_SMALL, INK2)

    # 5. warm-started search
    xs, ws, gap, ys, hs = 0.74, 0.93, 0.12, 0.33, 0.73
    steps = [
        ("Select", [(AST, 0.5, "PUCT with\nmemory prior and\npseudo-visits")]),
        ("Expand", [(LLM, 0.24, "LLM proposes"), (AST, 0.24, "memory adds")]),
        ("Evaluate", [(LLM, 0.24, r"LLM value $v$"), (AST, 0.24, r"memory $m,\ n_0$")]),
        ("Update", [(MUTED, 0.24, "rollout, backprop"), (LLM, 0.24, "reflect on failure")]),
    ]
    centres = []
    for i, (name, chips) in enumerate(steps):
        x = xs + i * (ws + gap)
        centres.append(x + ws / 2)
        rbox(ax, x, ys, ws, hs)
        text(ax, x + ws / 2, ys + hs - 0.095, name, FS_TITLE, weight="bold")
        top = ys + hs - 0.19
        for color, h, label in chips:
            shrink = 0.016 if len(chips) > 1 else 0
            rbox(ax, x + 0.05, top - h, ws - 0.1, h - shrink, fc=tint(color, 0.13), ec=color, r=0.03, z=3)
            text(ax, x + ws / 2, top - h / 2 - shrink / 2, label, FS_SMALL)
            top -= h
        if i:
            arrow(ax, [(x - gap, ys + hs / 2), (x, ys + hs / 2)])
    ym = ys + hs / 2
    rbox(ax, 0.09, ym - 0.17, 0.5, 0.34)
    text(ax, 0.34, ym, "New\ntask", FS_BODY)
    arrow(ax, [(0.59, ym), (xs, ym)])
    xe = xs + 4 * ws + 3 * gap
    rbox(ax, xe + 0.14, ym - 0.17, 0.5, 0.34, fc=tint(GOOD, 0.2), ec=GOOD)
    text(ax, xe + 0.39, ym, "Solution", FS_SMALL)
    arrow(ax, [(xe, ym), (xe + 0.14, ym)])
    wire(ax, [(centres[3], ys), (centres[3], 0.245)])
    arrow(ax, [(centres[3], 0.245), (centres[0], 0.245), (centres[0], ys)])
    rbox(ax, 1.86, 0.19, 1.55, 0.11, fc=BAND, ec="none", r=0.01, z=4)
    text(ax, 2.635, 0.245, "repeat until solved or out of budget", FS_SMALL, INK2)

    # memory feeds the search
    ybus = ys + hs + 0.13
    wire(ax, [(4.55, y0), (4.55, ybus), (centres[1], ybus)], color=AST, lw=1.0)
    arrow(ax, [(centres[1], ybus), (centres[1], ys + hs)], color=AST, lw=1.0)
    arrow(ax, [(centres[2], ybus), (centres[2], ys + hs)], color=AST, lw=1.0)
    text(ax, 3.9, ybus + 0.075, r"lookup with $\phi_\ell$", FS_SMALL, INK2)

    legend(ax, fig, [(swatch(LLM), "LLM"), (swatch(AST), "AST memory"), (dot("pos"), "success below"),
                     (dot("neg"), "verified dead"), (dot("open"), "unlabelled")], 0.08)
    return fig


def align_maths_for_pdf(fig) -> None:
    """Lower lines containing maths so they share a baseline with plain text in PDF output.

    The PDF backend rounds a maths box up to whole points and places the glyphs from that rounded
    top, which lifts the line by up to 1 pt.
    """
    parser = MathTextParser("path")
    for t in fig.axes[0].texts:
        if t.get_verticalalignment() == "baseline" and "$" in t.get_text():
            rounded, exact = (parser.parse(t.get_text(), dpi, t.get_fontproperties()) for dpi in (72, 7200))
            lift = (rounded.height - rounded.depth) - (exact.height - exact.depth) / 100
            x, y = t.get_position()
            t.set_position((x, y - lift / 72))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["default", RC]):     # whatever style the caller set, e.g. make_figures.py's petroff6
        fig = method_overview()
        align_maths_for_pdf(fig)
        # Dropping the timestamp keeps a rerun byte-stable, so only real changes show up in a diff.
        fig.savefig(OUT / "method_overview.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)
    print("wrote figures/method_overview.pdf")


if __name__ == "__main__":
    main()
