"""Figures of the AST-MCTS method in results/diagrams/, as vector PDF and 300-dpi PNG.

The hand-written arithmetic rules stand in as the example rule set in `state_lifting` and
`abstract_dag`. States, keys and counts in those two figures are computed by the real code, and
assertions stop the script if they no longer match the drawing. `state_lifting` reads the memory built from the
Game of 24 train trees, which the first memory condition on game24 makes:
`python -m experiments.run --suite game24 --conditions ast_propose`.

Figures are drawn at final size (5.5 in, the ICLR text width), so include them with
\\includegraphics[width=\\textwidth]{...} to keep the font sizes as designed.

Usage:  python -m experiments.diagrams
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath

from astsearch.envs.arithmetic import countdown, game24
from astsearch.lifting import WLLifter, load_rules
from astsearch.memory.ast_memory import ASTMemory
from astsearch.paths import DIAGRAMS as OUT
from astsearch.paths import Run
from astsearch.runner import load_traces

LIFTER = WLLifter(load_rules("handwritten", "arithmetic"))
MEMORY_TRACES = Run("arithmetic").traces / "game24_train_cold_s0.jsonl"
WIDTH = 5.5  # ICLR \textwidth in inches

# Entity colours match make_plots.py: memory = slot 1 (blue), LLM = slot 2 (orange), then slot 3.
# Dead ends are a dark neutral, not red: red/green fails the CVD check and red sits too close to the
# LLM orange. Dark-vs-light also survives greyscale printing, and every status carries a glyph.
AST, LLM, GOOD = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, RULE, HAIR, BAND = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9", "#f6f5f2"
DEAD = INK2

FS_TITLE, FS_BODY, FS_SMALL, FS_EQ = 7.2, 6.5, 6.0, 8.0  # points, at final size
LW, DASH = 0.7, (0, (3, 2))

_installed = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in _installed), "DejaVu Sans")
if SANS == "DejaVu Sans":
    print("Warning: no Arial-compatible font found; text may overflow boxes laid out for Arial metrics.")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS],
    "font.monospace": ["DejaVu Sans Mono"],
    "mathtext.fontset": "stix",             # Times-like maths, matching the ICLR body text
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType: many venues reject Type 3 fonts
    "savefig.facecolor": "white",
})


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


def rbox(ax, x, y, w, h, fc="white", ec=RULE, lw=LW, r=0.04, ls="-", z=2):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                           ls=ls, zorder=z)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=FS_BODY, color=INK, weight="normal", ha="center", z=6, **kw):
    """Text centred on y, one line at a time on explicit baselines.

    Matplotlib's va="center" centres the ink, so neighbouring labels with and without descenders
    ("Select", "Expand") sit at different heights. Fixed baselines keep every row aligned.
    """
    lines = s.split("\n")
    step = 1.24 * size / 72
    first = y + (len(lines) - 1) * step / 2 - 0.35 * size / 72
    for i, line in enumerate(lines):
        ax.text(x, first - i * step, line, fontsize=size, color=color, fontweight=weight, ha=ha,
                va="baseline", zorder=z, **kw)


def equation(ax, x, y, s, size=FS_EQ):
    """Display maths: centred on its full height, since a fraction has no single baseline."""
    ax.text(x, y, s, fontsize=size, color=INK, ha="center", va="center", zorder=6)


def hline(ax, x0, x1, y, color=HAIR, lw=0.5, z=1):
    ax.add_line(Line2D([x0, x1], [y, y], color=color, lw=lw, zorder=z))


def _corner_path(pts: list, r: float) -> MPath:
    """Polyline with its corners rounded to radius r."""
    pts = [np.array(p, float) for p in pts]
    verts, codes = [pts[0]], [MPath.MOVETO]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        ra = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(c - b) / 2)
        verts += [b + ra * (a - b) / np.linalg.norm(a - b), b, b + ra * (c - b) / np.linalg.norm(c - b)]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    return MPath(verts + [pts[-1]], codes + [MPath.LINETO])


def wire(ax, pts, color=INK2, lw=LW, ls="-", r=0.05, z=3):
    ax.add_patch(PathPatch(_corner_path(pts, r), fc="none", ec=color, lw=lw, ls=ls, capstyle="butt", zorder=z))


def arrow(ax, pts, color=INK2, lw=LW, ls="-", head=0.062, r=0.05, z=3):
    """Polyline ending in a filled arrowhead whose tip is exactly the last point."""
    tip, prev = np.array(pts[-1], float), np.array(pts[-2], float)
    d = (tip - prev) / np.linalg.norm(tip - prev)
    base = tip - head * d
    wire(ax, list(pts[:-1]) + [tuple(base + 0.01 * d)], color, lw, ls, r, z)
    n = np.array([-d[1], d[0]]) * head * 0.38
    ax.add_patch(Polygon([tip, base + n, base - n], closed=True, fc=color, ec="none", zorder=z))


def check(ax, x, y, s, color="white", lw=0.9, z=7):
    ax.add_line(Line2D([x - s, x - 0.25 * s, x + s], [y, y - 0.7 * s, y + 0.75 * s], color=color, lw=lw,
                       solid_capstyle="round", solid_joinstyle="round", zorder=z))


def cross(ax, x, y, s, color="white", lw=0.9, z=7):
    for sign in (1, -1):
        ax.add_line(Line2D([x - s, x + s], [y - sign * s, y + sign * s], color=color, lw=lw,
                           solid_capstyle="round", zorder=z))


def status_dot(ax, x, y, status, r=0.05, z=5):
    """Concrete search node: success below (aqua, tick), verified dead (dark, cross), unlabelled (hollow)."""
    if status == "open":
        ax.add_patch(Circle((x, y), r, fc="white", ec=MUTED, lw=LW, zorder=z))
        return
    ax.add_patch(Circle((x, y), r, fc=GOOD if status == "pos" else DEAD, ec="none", zorder=z))
    (check if status == "pos" else cross)(ax, x, y, r * 0.5, lw=0.7, z=z + 1)


CHIP_W, CHIP_H, TAG_R = 0.56, 0.17, 0.066


def class_tag(ax, cx, cy, letter, r=TAG_R):
    ax.add_patch(Circle((cx, cy), r, fc=tint(AST, 0.22), ec=AST, lw=0.6, zorder=7))
    text(ax, cx, cy, letter, FS_SMALL, INK, weight="bold", z=8)


def state_chip(ax, cx, cy, label, status, tag=None):
    """Concrete search node with its state printed in it; `tag` names its abstract class."""
    w, h = CHIP_W, CHIP_H
    fc, ec, tc, ls = {"pos": (tint(GOOD, 0.2), GOOD, INK, "-"), "neg": (DEAD, DEAD, "white", "-"),
                      "open": ("white", MUTED, INK2, DASH)}[status]
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, r=0.05, ls=ls, z=4)
    text(ax, cx + (0 if status == "open" else 0.015), cy, label, FS_BODY, tc)
    if status != "open":
        mark, color = (check, "#0b7a53") if status == "pos" else (cross, "white")
        mark(ax, cx - w / 2 + 0.07, cy, 0.028, color=color, lw=0.8)
    if tag:
        class_tag(ax, cx + w / 2, cy, tag)


def legend(ax, fig, items, y, x=None, gap=0.17, size=FS_SMALL):
    """Draw (painter, label) pairs in one row; centred on the figure unless x is given."""
    renderer = fig.canvas.get_renderer()
    widths = []
    for _, label in items:
        probe = ax.text(0, 0, label, fontsize=size)
        widths.append(probe.get_window_extent(renderer).width / fig.dpi)
        probe.remove()
    icon = 0.2
    total = sum(widths) + len(items) * icon + gap * (len(items) - 1)
    cur = (fig.get_figwidth() - total) / 2 if x is None else x
    for (paint, label), wd in zip(items, widths):
        paint(ax, cur + 0.08, y)
        text(ax, cur + icon, y, label, size, INK2, ha="left")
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


def panel_title(ax, x, y, letter, title):
    text(ax, x, y, f"({letter})", FS_TITLE, weight="bold", ha="left")
    text(ax, x + 0.19, y, title, FS_TITLE, weight="bold", ha="left")


def mini_tree(ax, x, y, w, h, tree, r=0.05):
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
        status_dot(ax, *pt, status, r=r)


# ---------------------------------------------------------------- relation-graph glyphs
ROLE_ORDER = {"divT": 0, "one": 1, "ltT": 2}
ROLE_STYLE = {"divT": (AST, AST, "white"), "one": (tint(AST, 0.3), AST, INK), "ltT": ("white", AST, INK)}
ROLE_TEXT = {"divT": "divides target", "one": "equals 1", "ltT": "below target, not a divisor"}
EDGE_STYLE = {"mkdiv": dict(color=INK2, lw=0.75), "eq": dict(color=INK2, lw=0.75, ls=(0, (2, 1.4))),
              "closes": dict(color=INK, lw=1.7)}
EDGE_TEXT = {"mkdiv": "one operation gives a divisor of target", "closes": "one operation reaches target",
             "eq": "equal values"}


def vertex_mark(role, r=0.052):
    fc, ec, _ = ROLE_STYLE[role]
    return lambda ax, x, y: ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.7, zorder=5))


def edge_mark(relation):
    return lambda ax, x, y: ax.add_line(Line2D([x - 0.07, x + 0.07], [y, y], zorder=5, **EDGE_STYLE[relation]))


def graph_glyph(ax, cx, cy, g, radius, node_r, numbers=None, z=5):
    """Draw a relation graph: fill encodes the vertex role, stroke encodes the edge relation."""
    order = sorted(g.nodes, key=lambda v: (ROLE_ORDER[g.nodes[v]["label"]], v))
    start = {2: 180, 3: 90, 4: 135}[len(order)]
    pos = {}
    for i, v in enumerate(order):
        angle = math.radians(start - 360 * i / len(order))
        pos[v] = np.array([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
    for u, v, data in g.edges(data=True):
        rels = data["label"].split(",")
        d = (pos[v] - pos[u]) / np.linalg.norm(pos[v] - pos[u])
        normal = np.array([-d[1], d[0]])
        for i, rel in enumerate(rels):
            off = normal * (i - (len(rels) - 1) / 2) * 0.03
            ax.add_line(Line2D(*zip(pos[u] + off, pos[v] + off), zorder=z - 1, solid_capstyle="butt",
                               **EDGE_STYLE[rel]))
    for v in order:
        fc, ec, tc = ROLE_STYLE[g.nodes[v]["label"]]
        ax.add_patch(Circle(pos[v], node_r, fc=fc, ec=ec, lw=0.7, zorder=z))
        if numbers:
            text(ax, *pos[v], numbers[v], FS_BODY, tc, z=z + 1)


def demo_graph() -> nx.Graph:
    """A generic relation graph for the overview figure, which is not tied to any one domain."""
    g = nx.Graph()
    g.add_nodes_from([(0, {"label": "divT"}), (1, {"label": "divT"}), (2, {"label": "ltT"})])
    g.add_edges_from([(0, 1, {"label": "closes"}), (0, 2, {"label": "mkdiv"}), (1, 2, {"label": "eq"})])
    return g


# ---------------------------------------------------------------- worked examples, from the real code
def lifted_pair() -> tuple:
    """Two states from different tasks that share one abstract key, read from the real memory."""
    memory = ASTMemory.from_traces(load_traces([MEMORY_TRACES]), LIFTER)
    pair = []
    for name, env in (("Game of 24", game24([2, 3, 8])), ("Countdown", countdown([2, 3, 10], 30))):
        s = env.initial_state()
        assert not env.solvable(s), "the running example is meant to be a true dead end"
        pair.append({"name": name, "target": env.target, "state": s, "text": env.format_state(s),
                     "keys": LIFTER.keys(s, env), "graph": LIFTER.graph(s, env), "hit": memory.lookup(s, env)})
    a, b = pair
    assert a["keys"]["exact"] != b["keys"]["exact"]
    assert all(a["keys"][lv] == b["keys"][lv] for lv in ("wl2", "wl1", "wl0"))
    assert a["hit"].dead and b["hit"].dead and a["hit"].level == "wl2"
    return memory, a, b


# Two small trees obeying the rules of each game. WIN = a terminal child reaches the target, FAIL = all
# terminal children failed, OPEN = generated but never expanded (the search had already stopped).
WIN, FAIL, OPEN = "win", "fail", "open"
TOY_TREES = [
    ("Game of 24", game24([1, 3, 4, 5]), ((1, 3, 4, 5), [
        ((3, 5, 5), [((5, 8), FAIL), ((2, 5), FAIL)]),
        ((3, 4, 4), [((3, 8), WIN), ((4, 7), OPEN)])])),
    ("Countdown", countdown([1, 4, 6, 7], 56), ((1, 4, 6, 7), [
        ((4, 6, 6), [((2, 6), FAIL), ((4, 12), FAIL)]),
        ((4, 7, 7), [((4, 14), WIN), ((7, 11), OPEN)])])),
]


def toy_trace(env, spec) -> dict:
    """Turn a TOY_TREES entry into a trace dict, applying the labelling rules of tracing.py."""
    nodes = []

    def visit(item, parent) -> tuple[bool, bool]:   # -> (success below, subtree exhausted)
        numbers, rest = item
        s = env.make_state(numbers)
        node = {"id": len(nodes), "parent": parent, "state": env.format_state(s), "terminal": False}
        nodes.append(node)
        if parent is not None:
            ps = env.parse_state(nodes[parent]["state"])
            assert s in {env.step(ps, a) for a in env.legal_actions(ps)}, f"illegal move to {numbers}"
        if rest == WIN:
            assert env.solvable(s)
            success, exhausted = True, False
        elif rest == FAIL:
            assert not env.solvable(s)
            success, exhausted = False, True
        elif rest == OPEN:
            success, exhausted = False, False
        else:
            kids = [visit(child, node["id"]) for child in rest]
            success, exhausted = any(k[0] for k in kids), all(k[1] for k in kids)
        node["success_below"], node["verified_dead"] = success, exhausted and not success
        return success, exhausted

    visit(spec, None)
    return {"task": env.task, "nodes": nodes}


def toy_memory() -> tuple:
    """Run the toy trees through the real ASTMemory. Returns (memory, traces, key -> class letter)."""
    traces = [toy_trace(env, spec) for _, env, spec in TOY_TREES]
    lifter = WLLifter(LIFTER.rules, levels=("wl1",))
    memory = ASTMemory.from_traces(traces, lifter)
    letters = {}
    for (_, env, _), trace in zip(TOY_TREES, traces):   # lettered by first appearance, so both trees read alike
        for n in trace["nodes"]:
            key = lifter.key(env.parse_state(n["state"]), env, "wl1")
            if (n["success_below"] or n["verified_dead"]) and key not in letters:
                letters[key] = "ABCDE"[len(letters)]
    assert len(letters) == 5 and set(letters) == {k for k in memory.stats}, "abstract_dag expects 5 classes"
    return memory, traces, letters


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

    # 2. LLM rule synthesis (the one LLM-driven offline stage)
    x2, w2 = 1.78, 1.96
    y2 = y1 - 0.74
    rbox(ax, x2, y2, w2, 0.74, fc=tint(LLM, 0.11), ec=LLM)
    block_title(ax, x2 + 0.07, y1 - 0.13, 2, "Synthesize lifting rules")
    text(ax, x2 + w2 / 2, y2 + 0.27, "An LLM reads the environment description\nand writes candidate rules as code. "
         "The rules\nthat best predict the tree labels are kept.", FS_SMALL, INK2)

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
    text(ax, x4 + w1 / 2, y0 + 0.235, "pos/neg counts per abstract\nstate, abstract transitions,\ndead-end skeletons",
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


# ---------------------------------------------------------------- figure 2: LLM rule synthesis
def llm_rule_synthesis():
    fig, ax = canvas(WIDTH, 2.78)
    top, bottom = 2.74, 1.5

    # inputs
    rbox(ax, 0.03, 2.1, 0.98, top - 2.1)
    text(ax, 0.52, top - 0.17, "Environment\ndescription", FS_TITLE, weight="bold")
    text(ax, 0.52, 2.27, "rules, state and action\nformats, sample states", FS_SMALL, INK2)
    rbox(ax, 0.03, 1.3, 0.98, 0.65)
    text(ax, 0.52, 1.8, "Labelled trees", FS_TITLE, weight="bold")
    text(ax, 0.52, 1.545, "tree-derived labels from\nheld-out source tasks;\nno oracle labels", FS_SMALL, INK2)

    # stages
    stages = [(1.21, 1.42, tint(LLM, 0.11), LLM, "LLM rule writer"), (2.8, 0.8, "white", RULE, "Validate"),
              (3.77, 0.8, "white", RULE, "Score"), (4.74, 0.73, tint(AST, 0.08), AST, r"Rule set $\mathcal{R}$")]
    for x, w, fc, ec, title in stages:
        rbox(ax, x, bottom, w, top - bottom, fc=fc, ec=ec)
        text(ax, x + w / 2, top - 0.13, title, FS_TITLE, weight="bold")
    y_body = 2.2
    text(ax, 3.2, y_body, "drop rules that\ncrash, vary between\nruns or hard-code\ntask values", FS_SMALL, INK2)
    text(ax, 4.17, y_body, "rank rules by how\nwell their keys\npredict held-out\ntree labels", FS_SMALL, INK2)
    text(ax, 5.105, y_body, "frozen for the\ndomain; lifting\nneeds no further\nLLM calls", FS_SMALL, INK2)

    # what a candidate looks like: rules are code, so lifting costs no LLM calls at search time
    text(ax, 1.92, 2.47, "writes candidate rules as code", FS_SMALL, INK2)
    rbox(ax, 1.27, 1.81, 1.3, 0.56, fc="white", ec=tint(LLM, 0.5), r=0.03, z=3)
    code = ["def divides(x, s, T):", "    return T % x == 0", "",
            "def reaches(x, y, s, T):", "    return T in ops(x, y)"]
    for i, line in enumerate(code):
        ax.text(1.32, 2.275 - 0.1 * i, line, fontsize=5.5, color=INK, ha="left", va="center", family="monospace",
                zorder=6)

    # funnel of candidate rules
    def cards(cx, kept, dropped):
        total, cw, gap = kept + dropped, 0.07, 0.022
        x0 = cx - (total * cw + (total - 1) * gap) / 2
        for i in range(total):
            x = x0 + i * (cw + gap)
            if i < kept:
                rbox(ax, x, bottom + 0.09, cw, 0.15, fc=tint(LLM, 0.45), ec=LLM, r=0.012, lw=0.5, z=5)
            else:
                rbox(ax, x, bottom + 0.09, cw, 0.15, fc="white", ec=MUTED, r=0.012, lw=0.5, z=5)
                cross(ax, x + cw / 2, bottom + 0.165, 0.024, color=INK2, lw=0.6)

    cards(1.92, 8, 0)
    cards(3.2, 5, 3)
    cards(4.17, 3, 2)
    cards(5.105, 3, 0)

    # flow
    ymid = 2.42
    for a, b in ((1.01, 1.21), (2.63, 2.8), (3.6, 3.77), (4.57, 4.74)):
        arrow(ax, [(a, ymid), (b, ymid)])
    arrow(ax, [(1.01, 1.4), (4.17, 1.4), (4.17, bottom)])

    # rule schema
    x_cols = [0.03, 0.62, 1.62, 3.55]
    head_y, row_h = 1.015, 0.2
    text(ax, 0.03, 1.17, "Rule schema: what the LLM provides for each domain (entries illustrative)", FS_TITLE,
         weight="bold", ha="left")
    for x, label in zip(x_cols, ("Rule", "Signature", "Arithmetic puzzles", "Blocksworld")):
        text(ax, x + 0.03, head_y, label, FS_SMALL, INK2, weight="bold", ha="left")
    rows = [
        ("entities", r"$(s,\tau)\mapsto$ objects", "remaining numbers", "blocks"),
        ("role", r"$(x,s,\tau)\mapsto$ label", "divides target, below target, ...",
         "clear, on table, in goal position, ..."),
        ("relation", r"$(x,y,s,\tau)\mapsto$ labels", "one operation reaches target, ...",
         "on(x, y), goal on(x, y), ..."),
        ("progress", r"$(s,\tau)\mapsto$ integer", "numbers left", "steps remaining"),
    ]
    hline(ax, 0.03, WIDTH - 0.03, head_y - 0.085, INK2, LW, z=3)
    for i, row in enumerate(rows):
        y = head_y - 0.085 - row_h * (i + 0.5)
        text(ax, x_cols[0] + 0.03, y, row[0], FS_SMALL, ha="left", family="monospace")
        text(ax, x_cols[1] + 0.03, y, row[1], FS_BODY, INK2, ha="left")
        text(ax, x_cols[2] + 0.03, y, row[2], FS_BODY, ha="left")
        text(ax, x_cols[3] + 0.03, y, row[3], FS_BODY, ha="left")
        hline(ax, 0.03, WIDTH - 0.03, y - row_h / 2, z=3)
    return fig


# ---------------------------------------------------------------- figure 3: lifting one state
def state_lifting():
    memory, a, b = lifted_pair()
    fig, ax = canvas(WIDTH, 2.48)
    rows = [(a, 1.76), (b, 0.96)]
    y_head = 2.4

    text(ax, 0.58, y_head, "Concrete state", FS_TITLE, weight="bold")
    text(ax, 2.0, y_head, r"Relation graph $G_\mathcal{R}(s,\tau)$", FS_TITLE, weight="bold")
    text(ax, 4.22, y_head, "Abstract keys and memory counts", FS_TITLE, weight="bold")

    for item, yc in rows:
        rbox(ax, 0.03, yc - 0.33, 1.1, 0.66)
        text(ax, 0.58, yc + 0.2, item["name"], FS_BODY, weight="bold")
        text(ax, 0.58, yc + 0.07, f"target {item['target']}", FS_SMALL, INK2)
        rbox(ax, 0.26, yc - 0.25, 0.64, 0.2, fc=tint(DEAD, 0.1), ec=MUTED, r=0.04)
        text(ax, 0.58, yc - 0.15, item["text"], FS_TITLE)
        numbers = {i: str(x) for i, x in enumerate(item["state"])}
        graph_glyph(ax, 2.0, yc - 0.02, item["graph"], 0.235, 0.095, numbers)
        arrow(ax, [(1.13, yc), (1.62, yc)])
        text(ax, 1.375, yc + 0.08, r"rules $\mathcal{R}$", FS_SMALL, INK2)

    # key table: a merged cell spanning both tasks means the two states share that key
    xk = [3.0, 3.38, 4.14, 4.9, 5.19]        # level | game24 | countdown | pos | neg
    edge = 5.47
    y_tab, row_h = 2.19, 0.325
    y_join = 1.36
    for _, yc in rows:
        wire(ax, [(2.33, yc), (2.58, yc), (2.58, y_join)], r=0.04)
    arrow(ax, [(2.58, y_join), (xk[0] - 0.04, y_join)])
    text(ax, 2.78, y_join + 0.08, "WL hash", FS_SMALL, INK2)
    for x0, x1, label in ((xk[1], xk[2], a["name"]), (xk[2], xk[3], b["name"]), (xk[3], xk[4], "pos"),
                          (xk[4], edge, "neg")):
        text(ax, (x0 + x1) / 2, y_tab, label, FS_SMALL, INK2, weight="bold")
    text(ax, xk[0] + 0.02, y_tab, "Level", FS_SMALL, INK2, weight="bold", ha="left")
    hline(ax, xk[0], edge, y_tab - 0.085, INK2, LW, z=3)
    names = {"exact": "exact", "wl2": r"WL$_2$", "wl1": r"WL$_1$", "wl0": r"WL$_0$"}
    y_of = {}
    for i, lv in enumerate(names):
        y = y_of[lv] = y_tab - 0.085 - row_h * (i + 0.5)
        text(ax, xk[0] + 0.02, y, names[lv], FS_BODY, ha="left")
        key = a["keys"][lv]
        if lv == "exact":
            for x, item in ((xk[1], a), (xk[2], b)):
                rbox(ax, x + 0.025, y - 0.115, 0.71, 0.23, fc="white", ec=RULE, r=0.03)
                target, numbers = item["keys"][lv].split("|")[1:]
                text(ax, x + 0.38, y, f"{target}\n{numbers}", 5.4, family="monospace")
        else:
            rbox(ax, xk[1] + 0.025, y - 0.115, xk[3] - xk[1] - 0.05, 0.23, fc=tint(AST, 0.14), ec=AST, r=0.03)
            _, n_left, body = key.split("|")
            xm = (xk[1] + xk[3]) / 2
            if lv == "wl0":   # WL_0 is the multiset of vertex roles, so draw the roles themselves
                text(ax, xm - 0.17, y, n_left, 5.8, family="monospace")
                for j, role in enumerate(body.split(",")):
                    vertex_mark(role, 0.042)(ax, xm + 0.04 + 0.12 * j, y)
            else:
                text(ax, xm, y, f"{n_left}  {body[:10]}…", 5.8, family="monospace")
        pos, neg = memory.stats.get(key, ("–", "–"))
        text(ax, (xk[3] + xk[4]) / 2, y, str(pos), FS_BODY)
        text(ax, (xk[4] + edge) / 2, y, str(neg), FS_BODY)
        hline(ax, xk[0], edge, y - row_h / 2)

    # verdict, read from the finest level that matched
    hit = a["hit"]
    y_hit = y_of[hit.level]
    rbox(ax, xk[3] + 0.04, y_hit - 0.115, edge - xk[3] - 0.05, 0.23, fc="none", ec=DEAD, lw=1.0, r=0.03, z=5)
    text(ax, 4.235, y_of["wl0"] - 0.285,
         "Counts come from Game of 24 trees only. Finest match:\n"
         f"pos = {hit.pos}, neg = {hit.neg} ≥ {memory.cfg.dead_min}, so both states hit a dead-end skeleton",
         FS_SMALL, INK)

    # the example's own roles and relations double as the legend
    rbox(ax, 0.01, 0.02, WIDTH - 0.02, 0.4, fc=BAND, ec="none", r=0.04, z=0)
    text(ax, 0.1, 0.22, r"Example rules $\mathcal{R}$", FS_BODY, weight="bold", ha="left")
    text(ax, 1.1, 0.31, "role", FS_SMALL, ha="left", family="monospace")
    text(ax, 1.1, 0.13, "relation", FS_SMALL, ha="left", family="monospace")
    roles = sorted({data["label"] for _, data in a["graph"].nodes(data=True)}, key=ROLE_ORDER.get)
    relations = [r for r in EDGE_TEXT if any(data["label"] == r for *_, data in a["graph"].edges(data=True))]
    legend(ax, fig, [(vertex_mark(r), ROLE_TEXT[r]) for r in roles], 0.31, x=1.68)
    legend(ax, fig, [(edge_mark(r), EDGE_TEXT[r]) for r in relations], 0.13, x=1.68, gap=0.32)
    return fig


# ---------------------------------------------------------------- figure 4: trees -> abstract DAG
def abstract_dag():
    memory, traces, letters = toy_memory()
    fig, ax = canvas(WIDTH, 2.78)
    top = 2.7
    text(ax, 1.36, top, "Concrete search trees with tree-derived labels", FS_TITLE, weight="bold")
    text(ax, 4.26, top, "Abstract DAG in the AST memory", FS_TITLE, weight="bold")

    # concrete trees
    col_x = [0.33, 1.02, 1.71, 2.34]
    leaf_gap = 0.205
    glyphs = {}
    for (name, env, _), trace, y_top in zip(TOY_TREES, traces, (2.52, 1.34)):
        T = env.target
        text(ax, 0.03, y_top, f"{name}, target {T}", FS_SMALL, INK2, ha="left")
        nodes = trace["nodes"]
        kids = {n["id"]: [c for c in nodes if c["parent"] == n["id"]] for n in nodes}
        depth = {0: 0}
        for n in nodes[1:]:
            depth[n["id"]] = depth[n["parent"]] + 1
        y_of = {}
        leaves = [n for n in nodes if not kids[n["id"]]]
        for k, n in enumerate(leaves):
            y_of[n["id"]] = y_top - 0.16 - leaf_gap * k
        for n in reversed(nodes):
            if kids[n["id"]]:
                y_of[n["id"]] = sum(y_of[c["id"]] for c in kids[n["id"]]) / len(kids[n["id"]])
        for n in nodes:
            status = "pos" if n["success_below"] else "neg" if n["verified_dead"] else "open"
            s = env.parse_state(n["state"])
            letter = letters.get(LIFTER.key(s, env, "wl1")) if status != "open" else None
            x, y = col_x[depth[n["id"]]], y_of[n["id"]]
            state_chip(ax, x, y, n["state"], status, letter)
            if letter:
                glyphs.setdefault(letter, LIFTER.graph(s, env))
            for c in kids[n["id"]]:
                xc = col_x[depth[c["id"]]]
                xm = (x + xc) / 2 + 0.035
                wire(ax, [(x + CHIP_W / 2, y), (xm, y), (xm, y_of[c["id"]]), (xc - CHIP_W / 2, y_of[c["id"]])],
                     RULE, LW, r=0.03)
            if status == "pos" and not kids[n["id"]]:   # the winning terminal step
                arrow(ax, [(x + CHIP_W / 2 + TAG_R, y), (col_x[3] - 0.13, y)], color=RULE, head=0.05)
                rbox(ax, col_x[3] - 0.13, y - CHIP_H / 2, 0.26, CHIP_H, fc=tint(GOOD, 0.2), ec=GOOD, r=0.05, z=4)
                text(ax, col_x[3], y, str(T), FS_BODY, weight="bold")

    # abstract DAG: layout follows the data (column = numbers left, dead branch on top)
    dag = memory.dag("wl1")
    bw, bh = 0.68, 0.62
    cols, y_rows = {4: 3.02, 3: 3.9, 2: 4.78}, {"top": 1.66, "mid": 1.14, "bottom": 0.62}
    place = {}
    for key, letter in letters.items():
        n_left = int(key.split("|")[1][2:])
        pos, neg = dag.nodes[key]["pos"], dag.nodes[key]["neg"]
        row = "mid" if n_left == 4 else "top" if neg else "bottom"
        x, y = cols[n_left], y_rows[row]
        place[key] = (x, y)
        dead = pos == 0 and neg >= memory.cfg.dead_min
        rbox(ax, x, y, bw, bh, fc=tint(DEAD, 0.16) if dead else tint(AST, 0.08), ec=DEAD if dead else AST,
             lw=1.3 if dead else LW)
        class_tag(ax, x + 0.1, y + bh - 0.1, letter)
        graph_glyph(ax, x + bw / 2 + 0.03, y + bh / 2 + 0.06, glyphs[letter], 0.135 if n_left == 4 else 0.125, 0.036)
        text(ax, x + bw / 2, y + 0.085, f"pos {pos}   neg {neg}", FS_SMALL)
        if dead:
            text(ax, x + bw, y + bh + 0.08, f"dead-end skeleton: pos = 0, neg ≥ {memory.cfg.dead_min}", FS_SMALL,
                 weight="bold", ha="right")
    for (u, v), count in memory.edges.items():
        (xu, yu), (xv, yv) = place[u], place[v]
        if yu == yv:
            arrow(ax, [(xu + bw, yu + bh / 2), (xv, yv + bh / 2)], color=AST, head=0.055)
            text(ax, (xu + bw + xv) / 2 - 0.012, yu + bh / 2 + 0.075, str(count), FS_SMALL, INK2)
        else:
            up = yv > yu
            start = (xu + bw / 2, yu + bh if up else yu)
            arrow(ax, [start, (xu + bw / 2, yv + bh / 2), (xv, yv + bh / 2)], color=AST, head=0.055)
            text(ax, xu + bw / 2 + 0.2, yv + bh / 2 + 0.075, str(count), FS_SMALL, INK2)

    # lifting arrow
    arrow(ax, [(2.55, 1.36), (2.96, 1.36)], lw=1.2, head=0.08)
    text(ax, 2.745, 1.47, r"lift with $\mathcal{R}$", FS_SMALL, INK2)
    text(ax, 2.745, 1.23, "merge\nand count", FS_SMALL, INK2)

    def tag(a_, x_, y_):
        class_tag(a_, x_, y_, "A", r=0.056)

    def flow(a_, x_, y_):
        arrow(a_, [(x_ - 0.07, y_), (x_ + 0.09, y_)], color=AST, head=0.05)

    legend(ax, fig, [(dot("pos"), "success below (pos)"), (dot("neg"), "verified dead (neg)"),
                     (dot("open"), "unlabelled, not counted"), (tag, "abstract class"), (flow, "transition count")],
           0.25, gap=0.13)
    legend(ax, fig, [(vertex_mark("divT"), "divides target"), (vertex_mark("one"), ROLE_TEXT["one"]),
                     (vertex_mark("ltT"), "below target"), (edge_mark("mkdiv"), "gives a divisor"),
                     (edge_mark("closes"), "reaches target"), (edge_mark("eq"), "equal")], 0.08, gap=0.13)
    return fig


# ---------------------------------------------------------------- figure 5: warm-started search
def warm_started_search():
    fig, ax = canvas(WIDTH, 3.0)

    # (a) lookup ladder
    panel_title(ax, 0.03, 2.9, "a", r"Memory lookup for a child state $c$")
    ladder = [("base rate", r"$m=a/(a+b)$", "white", RULE, "-"),
              (r"WL$_0$", r"$\mathrm{pos},\ \mathrm{neg}$", tint(AST, 0.14), AST, "-"),
              (r"WL$_1$", r"$\mathrm{pos},\ \mathrm{neg}$", tint(AST, 0.14), AST, "-"),
              (r"WL$_H$", r"$\mathrm{pos},\ \mathrm{neg}$", tint(AST, 0.14), AST, "-"),
              ("exact", r"$<n_{\min}$ labels: skip", "white", MUTED, DASH)]
    x0, bw, bh, step, y = 0.2, 1.16, 0.19, 0.27, 2.68
    ys = []
    for i, (name, body, fc, ec, ls) in enumerate(ladder):
        rbox(ax, x0, y - bh / 2, bw, bh, fc=fc, ec=ec, r=0.03, ls=ls)
        text(ax, x0 + 0.05, y, name, FS_SMALL, ha="left")
        text(ax, x0 + bw - 0.05, y, body, FS_SMALL, INK2 if i else INK, ha="right")
        ys.append(y)
        y -= step
    for ya, yb in zip(ys, ys[1:]):
        arrow(ax, [(x0 + bw / 2, ya - bh / 2), (x0 + bw / 2, yb + bh / 2)], color=AST, head=0.05)
    ax.text(x0 - 0.09, (ys[0] + ys[-1]) / 2, "coarse to fine", fontsize=FS_SMALL, color=INK2, rotation=90,
            ha="center", va="center")
    equation(ax, 1.86, 2.2, r"$m \leftarrow \dfrac{\mathrm{pos}+\kappa\,m}{\mathrm{pos}+\mathrm{neg}+\kappa}$")
    text(ax, 1.86, 1.86, "each level refines the\ncoarser estimate", FS_SMALL, INK2)

    # outcome
    y_box, h_box = 1.04, 0.42
    rbox(ax, 0.03, y_box, 2.33, h_box, fc=tint(AST, 0.08), ec=AST, r=0.03)
    arrow(ax, [(x0 + bw / 2, ys[-1] - bh / 2), (x0 + bw / 2, y_box + h_box)], color=AST, head=0.05)
    text(ax, 1.195, y_box + h_box / 2,
         r"Finest match sets $n_0=\min(\beta\,(\mathrm{pos}+\mathrm{neg}),\ n_{\max})$" + "\n"
         + r"If $\mathrm{pos}=0,\ \mathrm{neg}\geq\nu$: dead-end skeleton, $m=0,\ n_0=n_{\mathrm{dead}}$" + "\n"
         + "No level matched: the child stays cold", FS_SMALL)

    # (b) one expansion
    panel_title(ax, 2.52, 2.9, "b", "Children of one expansion")
    xs, ysn, r_s, xc, r_c = 2.74, 2.22, 0.13, 3.1, 0.085
    ax.add_patch(Circle((xs, ysn), r_s, fc="white", ec=INK2, lw=0.9, zorder=5))
    text(ax, xs, ysn, r"$s$", 8.5)
    rows = [
        ("hit", 2.66, "LLM action, memory hit", r"prior mixes $v$ and $m$; $n_0$ pulls $Q$ toward $m$"),
        ("dead", 2.22, "LLM action, dead-end skeleton", r"suppressed, not removed: $Q$ and prior near 0"),
        ("miss", 1.78, "LLM action, no memory match", r"as in cold LATS: $n_0=0$, prior from $v$ alone"),
        ("prop", 1.3, "Memory action", "top legal action by $m$ that the LLM missed;\nnever a remembered dead end"),
    ]
    for kind, yc, head, body in rows:
        if kind == "prop":
            wire(ax, [(xs, ysn - r_s), (xs, yc), (xc - r_c, yc)], color=AST, lw=0.9, ls=DASH, r=0.04)
        elif yc == ysn:
            wire(ax, [(xs + r_s, yc), (xc - r_c, yc)], color=LLM, lw=0.9)
        else:
            trunk = xs + r_s + 0.07
            wire(ax, [(xs + r_s, ysn), (trunk, ysn), (trunk, yc), (xc - r_c, yc)], color=LLM, lw=0.9, r=0.04)
        fc, ec = {"dead": (DEAD, DEAD), "miss": ("white", MUTED)}.get(kind, (tint(AST, 0.2), AST))
        ax.add_patch(Circle((xc, yc), r_c, fc=fc, ec=ec, lw=0.8, zorder=5))
        if kind == "dead":
            cross(ax, xc, yc, 0.04, lw=1.0)
        lines = body.count("\n")
        text(ax, xc + 0.15, yc + 0.08 + 0.04 * lines, head, FS_BODY, weight="bold", ha="left")
        text(ax, xc + 0.15, yc - 0.06, body, FS_SMALL, INK2, ha="left")

    # (c) equations
    panel_title(ax, 0.03, 0.87, "c", r"Warm-started PUCT, for a child $c$ with visits $n$ and value sum $w$")
    rbox(ax, 0.01, 0.02, WIDTH - 0.02, 0.73, fc=BAND, ec="none", r=0.04, z=0)
    y_eq = 0.48
    equation(ax, 0.72, y_eq, r"$Q(c)=\dfrac{w+n_0\,m}{n+n_0}$")
    equation(ax, 2.25, y_eq, r"$P(c)\propto(v+\epsilon)^{1-\lambda}\,(m+\epsilon)^{\lambda}$")
    equation(ax, 4.28, y_eq, r"$\mathrm{score}(c)=Q(c)+c_{\mathrm{puct}}\,P(c)\,\dfrac{\sqrt{1+N}}{1+n+n_0}$")
    text(ax, 0.72, 0.13, "pseudo-visits pull $Q$ toward $m$", FS_SMALL, INK2)
    text(ax, 2.25, 0.13, r"LLM value mixed with memory", FS_SMALL, INK2)
    text(ax, 4.28, 0.13, r"$N$: real and pseudo-visits of all children of $s$", FS_SMALL, INK2)
    return fig


FIGURES = {"method_overview": method_overview, "llm_rule_synthesis": llm_rule_synthesis,
           "state_lifting": state_lifting, "abstract_dag": abstract_dag, "warm_started_search": warm_started_search}


def align_maths_for_pdf(fig) -> None:
    """Lower lines containing maths so they share a baseline with plain text in PDF output.

    The PDF backend rounds a maths box up to whole points and places the glyphs from that rounded
    top, which lifts the line by up to 1 pt. PNG output is unaffected, so call this after saving it.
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
    for name, build in FIGURES.items():
        fig = build()
        fig.savefig(OUT / f"{name}.png", dpi=300)
        align_maths_for_pdf(fig)
        # Dropping the timestamp keeps a rerun byte-stable, so only real changes show up in a diff.
        fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)
        print(f"wrote {OUT / name}.pdf and .png")


if __name__ == "__main__":
    main()
