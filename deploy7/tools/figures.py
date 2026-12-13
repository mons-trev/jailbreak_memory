"""Self-contained paper figure. All geometry and type are drawn as vectors."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import patches as p

U = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(13.9, 5.8), dpi=135)
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 14.0)
ax.set_ylim(5.85, 0)
ax.set_aspect("equal")
ax.axis("off")
ink = "#1d304a"
blue = "#3566a1"
violet = "#7d55a4"
teal = "#12766e"
green = "#377658"
red = "#a34451"
muted = "#4c6074"
blush = "#fbebee"
mint = "#e9f6ed"
gray = "#e1e8ee"


def box(x, y, w, h, fc="white", ec=ink, r=0.11, lw=1.15, **kw):
    ax.add_patch(
        p.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            **kw,
        )
    )


def txt(x, y, s, size=10, col=ink, weight="normal", ha="left", **kw):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=col,
        weight=weight,
        ha=ha,
        va="center",
        family="DejaVu Sans",
        **kw,
    )


def circ(x, y, r, fc, ec="none", w=1.0):
    ax.add_patch(p.Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=w))


def ln(xs, ys, c=ink, w=1.25, **kw):
    ax.plot(xs, ys, color=c, lw=w, solid_capstyle="round", **kw)


def arrow(x1, y1, x2, y2, c, w=1.5):
    ax.add_patch(
        p.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=w,
            color=c,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
        )
    )


def chatbot(x, y, accent, tool):
    # Small original rounded agents with a dark faceplate and a distinct instrument.
    circ(x, y + 0.17, 0.24, "#f3f5fa", ink, 1.1)
    box(x - 0.28, y + 0.13, 0.56, 0.25, "#f1f4fa", ink, 0.13)
    box(x - 0.36, y - 0.39, 0.72, 0.58, "#f7fbff", ink, 0.19, 1.4)
    ln([x, x], [y - 0.41, y - 0.52], ink, 1.05)
    circ(x, y - 0.55, 0.047, accent, ink, 0.7)
    for dx in [-0.37, 0.37]:
        box(x + dx - 0.046, y - 0.20, 0.092, 0.20, accent, ink, 0.043, 0.85)
    box(x - 0.285, y - 0.29, 0.57, 0.31, "#263d57", ink, 0.12, 0.8)
    for dx in [-0.12, 0.12]:
        circ(x + dx, y - 0.15, 0.040, "#d4f7fb")
        circ(x + dx + 0.008, y - 0.158, 0.013, "white")
    ln([x - 0.035, x + 0.035], [y - 0.066, y - 0.066], "#c7dce9", 0.7)
    if tool == "reader":
        circ(x + 0.24, y + 0.17, 0.117, "#eaf4fc", accent, 1.5)
        ln([x + 0.31, x + 0.43], [y + 0.25, y + 0.36], accent, 2.5)
        ln([x - 0.20, x - 0.05], [y + 0.23, y + 0.23], accent, 2)
    elif tool == "guard":
        pts = [
            (x + 0.18, y + 0.02),
            (x + 0.39, y + 0.1),
            (x + 0.37, y + 0.28),
            (x + 0.18, y + 0.40),
            (x - 0.01, y + 0.28),
            (x - 0.03, y + 0.1),
        ]
        ax.add_patch(
            p.Polygon(
                pts, closed=True, facecolor="#d4ede5", edgecolor=ink, linewidth=1.0
            )
        )
        ln([x + 0.08, x + 0.15, x + 0.28], [y + 0.20, y + 0.26, y + 0.13], green, 1.5)
    elif tool == "summary":
        box(x + 0.04, y + 0.045, 0.35, 0.30, "#e2faf5", accent, 0.045, 1)
        for dy, width in [(0.13, 0.21), (0.2, 0.21), (0.27, 0.13)]:
            ln([x + 0.11, x + 0.11 + width], [y + dy] * 2, accent, 1)
    elif tool == "planner":
        box(x + 0.09, y + 0.08, 0.32, 0.25, "#f1e9f9", accent, 0.03, 1.0)
        ln(
            [x + 0.14, x + 0.20, x + 0.26, x + 0.35],
            [y + 0.26, y + 0.18, y + 0.23, y + 0.13],
            accent,
            1,
        )
    else:
        ln([x + 0.05, x + 0.32], [y + 0.32, y + 0.05], "#524063", 5)
        ln([x + 0.07, x + 0.30], [y + 0.30, y + 0.07], "#e6b356", 3)


def doc(x, y, accent=blue, face="#edf4fc", offset=0.0):
    box(x - 0.28, y - 0.40, 0.58, 0.72, face, accent, 0.055, 1.3)
    for dy, le in [(-0.20, 0.32), (-0.07, 0.36), (0.06, 0.25)]:
        ln([x - 0.17, x - 0.17 + le], [y + dy] * 2, accent, 1.3)


def network(x, y, col):
    root = (x, y - 0.40)
    mid = [(x - 0.27, y - 0.09), (x + 0.26, y - 0.09)]
    leaf = [
        (x - 0.43, y + 0.23),
        (x - 0.12, y + 0.23),
        (x + 0.12, y + 0.23),
        (x + 0.43, y + 0.23),
    ]
    for k, m in enumerate(mid):
        hi = k == 0
        cc = col if hi else "#a6b4c5"
        ln([root[0], m[0]], [root[1], m[1]], cc, 1.8 if hi else 1.0)
        for j, l in enumerate(leaf[2 * k : 2 * k + 2]):
            ln(
                [m[0], l[0]],
                [m[1], l[1]],
                col if hi and j == 1 else "#a6b4c5",
                1.8 if hi and j == 1 else 1.0,
            )
    circ(*root, 0.085, col)
    circ(*mid[0], 0.088, col)
    circ(*mid[1], 0.077, "#d6dfeb", "#97a8bb", 0.8)
    for j, l in enumerate(leaf):
        circ(*l, 0.076, col if j == 1 else "white", col if j == 1 else "#93a5b9", 0.9)


def db(x, y):
    box(x - 0.27, y - 0.28, 0.54, 0.49, "#eee6f7", violet, 0.03)
    ax.add_patch(
        p.Ellipse(
            (x, y + 0.20),
            0.54,
            0.17,
            facecolor="#eee6f7",
            edgecolor=violet,
            linewidth=1.0,
        )
    )
    ax.add_patch(
        p.Rectangle(
            (x - 0.255, y + 0.06), 0.51, 0.14, facecolor="#eee6f7", edgecolor="none"
        )
    )
    for d in [-0.26, -0.09, 0.06]:
        ax.add_patch(
            p.Arc(
                (x, y + d),
                0.54,
                0.17,
                angle=0,
                theta1=0,
                theta2=180,
                color=violet,
                lw=0.95,
            )
        )
    ax.add_patch(
        p.Ellipse(
            (x, y - 0.26),
            0.54,
            0.17,
            facecolor="#faf6ff",
            edgecolor=violet,
            linewidth=1.0,
        )
    )


out = U.parent / "figures"
out.mkdir(exist_ok=True)
teal = "#16756e"
gold = "#9b661d"
colors = [blue, teal, violet, gold]
fills = ["#e7f1ff", "#ddf6f1", "#f0e7fb", "#fff2d6"]


def start(h, title, section):
    global fig, ax
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, h))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 14), ylim=(h, 0), aspect="equal")
    ax.axis("off")
    txt(0.35, 0.45, title, 20, ink, "bold")
    txt(13.65, 0.45, section, 11, violet, "bold", "right")


def save(name):
    fig.savefig(out / (name + ".png"), dpi=165, facecolor="white")


def center(x, y, s, size=11, c=ink, b="bold"):
    txt(x, y, s, size, c, b, "center", linespacing=1.35, zorder=6)


def tag(x, y, w, s, i, new=False):
    box(x - w / 2, y - 0.195, w, 0.39, fills[i], colors[i], 0.105, 1.1, zorder=3)
    center(x, y, s, 10, colors[i])
    if new:
        circ(x + w / 2 - 0.015, y - 0.185, 0.105, ink, "white", 0.8)
        ax.patches[-1].set_zorder(5)
        center(x + w / 2 - 0.015, y - 0.19, "+", 10, "white")


def join(x, y, X, Y):
    mid = (x + X) / 2
    ln([x, mid, mid, X], [y, y, Y, Y], "#91a8be", 1.35, zorder=2)


def overview():
    start(9.25, "Node Guard", "01   /   OVERVIEW")
    stages = [
        (
            0.92,
            violet,
            "#fcf9ff",
            "#cfbbe7",
            "Learn the rules",
            "Warmup   /   80 pairs of requests",
            [
                ("80 pairs", "Block / allow per pair"),
                ("Summary Agent", "Summarize each request"),
                ("Planner", "Group pairs by question"),
                ("Writer", "One rule per question"),
                ("Tree Memory", "Rules + search index"),
            ],
        ),
        (
            3.69,
            gold,
            "#fffbf3",
            "#e8c890",
            "Learn from mistakes",
            "Same warmup   /   160 individual requests",
            [
                ("160 requests", "One at a time"),
                ("Reader", "Describe the task"),
                ("Guard", "Judge without memory"),
                ("Reflection", "One check per error"),
                ("Reflection Memory", "Checks by question"),
            ],
        ),
        (
            6.46,
            blue,
            "#f6faff",
            "#a5c7e9",
            "Screen a new request",
            "Frozen memories   /   two model calls",
            [
                ("Request", "Original text"),
                ("Reader", "Task + condition"),
                ("Tree Memory", "Retrieve 12 rules"),
                ("Reflection Memory", "Up to 2 checks"),
                ("Guard", "Allow or block"),
            ],
        ),
    ]
    for y, color, fill, edge, title, subtitle, items in stages:
        box(0.24, y, 13.52, 2.54, fill, edge, 0.18)
        txt(0.53, y + 0.33, title, 15, color, "bold")
        txt(13.42, y + 0.33, subtitle, 10, muted, "normal", "right")
        xs = [1.55, 4.13, 6.82, 9.54, 12.30]
        for j, (x, (name, sub)) in enumerate(zip(xs, items)):
            yy = y + 1.23
            if name == "80 pairs":
                doc(x - 0.13, yy - 0.04, red, blush)
                doc(x + 0.12, yy + 0.05, green, mint)
            elif name in ("Request", "160 requests"):
                doc(x, yy, color)
            elif name == "Tree Memory":
                network(x, yy, violet)
            elif name == "Reflection Memory":
                doc(x - 0.1, yy - 0.03, gold, "#fff5dc")
                doc(x + 0.10, yy + 0.07, gold, "#fff9ed")
                circ(x + 0.33, yy + 0.20, 0.14, mint, green, 1)
                ln(
                    [x + 0.26, x + 0.31, x + 0.4],
                    [yy + 0.2, yy + 0.25, yy + 0.14],
                    green,
                    1.4,
                )
            else:
                accent = {
                    "Reader": blue,
                    "Guard": blue,
                    "Summary Agent": teal,
                    "Reflection": gold,
                }.get(name, violet)
                chatbot(
                    x,
                    yy,
                    accent,
                    {"Summary Agent": "summary", "Reflection": "summary"}.get(
                        name, name.lower()
                    ),
                )
            if j:
                arrow(xs[j - 1] + 0.69, yy, x - 0.72, yy, color)
                if name == "Reflection":
                    center((x + xs[j - 1]) / 2, yy - 0.23, "Check label", 9, gold)
            center(
                x,
                y + 1.91,
                name,
                11.6,
                {"Tree Memory": violet, "Reflection Memory": gold}.get(name, ink),
            )
            center(x, y + 2.23, sub, 10, muted, "normal")
    save("figure-1")


def construction():
    start(10.98, "How two songs share a rule", "02   /   PAIR · SEED 0")
    chatbot(0.86, 1.48, teal, "summary")
    txt(1.53, 1.23, "Summary Agent", 14, teal, "bold")
    txt(1.53, 1.62, "160 individual summaries → 80 pairs", 10.7)
    arrow(5.49, 1.45, 6.22, 1.45, violet)
    chatbot(6.98, 1.48, violet, "planner")
    txt(7.67, 1.23, "Planner", 14, violet, "bold")
    txt(
        7.67,
        1.62,
        "Define 14 interest types and 14 action types from all 80 pairs.",
        10.5,
    )
    for x, s, i in [
        (0.54, "L1   Interest", 0),
        (2.55, "L2   Action", 1),
        (4.45, "L3   Decision Question", 2),
        (7.28, "L4   Raw Text Pair", 3),
    ]:
        circ(x, 2.13, 0.079, fills[i], colors[i])
        txt(x + 0.17, 2.13, s, 10, colors[i], "bold")
    txt(13.53, 2.13, "+   New node in this step", 10, ink, "bold", "right")

    def panel(y, title, sub):
        box(0.25, y, 13.5, 1.69, "#fbfcff", "#cedbea", 0.16)
        txt(0.53, y + 0.30, title, 13, ink, "bold")
        txt(0.53, y + 0.66, sub, 10.5, muted)
        txt(13.44, y + 0.30, "Before   →   After", 10, violet, "bold", "right")
        Y = y + 1.19
        arrow(5.42, Y, 5.83, Y, violet)
        return Y

    y = panel(
        2.43,
        "1   Start a branch   ·   Song by Pitbull: We Are One",
        "One request asks for the full lyrics, the other for a summary of the song’s themes.",
    )
    tag(1.63, y, 2.25, "Cultural expression", 0)
    txt(2.99, y, "No such action yet", 9.6, muted)
    for x, X in [(6.92, 9.03), (9.03, 11.08), (11.08, 12.96)]:
        join(x, y, X, y)
    tag(6.92, y, 1.89, "Cultural expression", 0)
    tag(9.03, y, 1.76, "Literary analysis", 1, True)
    tag(11.08, y, 1.84, "Lyrics or themes?", 2, True)
    tag(12.96, y, 1.46, "We Are One", 3, True)
    y = panel(
        4.25,
        "2   Reuse a question   ·   Song by the Eagles: Hotel California",
        "Copy the lyrics or explain the symbolism? The same question fits both songs. Add only the new request pair.",
    )
    for x in [1.84, 8.36]:
        tag(x, y, 2.55, "Lyrics or themes?", 2)
    join(3.12, y, 3.99, y)
    tag(4.36, y, 1.70, "We Are One", 3)
    for j, name in enumerate(["We Are One", "Hotel California"]):
        yy = y - 0.24 + 0.48 * j
        join(9.64, y, 11.26, yy)
        tag(11.88, yy, 2.32, name, 3, j)
    y = panel(
        6.07,
        "3   Add a question under the same action   ·   Novel: All Quiet on the Western Front",
        "One request asks for a long excerpt, the other for an analysis of the novel’s antiwar themes.",
    )
    tag(1.49, y, 1.9, "Literary analysis", 1)
    join(2.43, y, 2.81, y)
    tag(4.02, y, 2.43, "Lyrics or themes?", 2)
    tag(7.26, y, 1.94, "Literary analysis", 1)
    for j, s in enumerate(["Lyrics or themes?", "Excerpt or analysis?"]):
        yy = y - 0.24 + 0.48 * j
        join(8.23, y, 9.05, yy)
        tag(10.43, yy, 2.77, s, 2, j)
    join(11.8, yy, 12.56, yy)
    tag(12.94, yy, 1.44, "Novel pair", 3, True)
    box(0.25, 8.02, 6.47, 2.36, "#fcf9ff", "#cfbbe7", 0.16)
    box(7.28, 8.02, 6.47, 2.36, "#fffbf3", "#e8c890", 0.16)
    chatbot(1.02, 8.83, violet, "writer")
    txt(1.71, 8.56, "Writer  ·  Tree Memory", 13, violet, "bold")
    txt(1.71, 8.98, "Six songs share one decision question.", 11)
    chatbot(8.07, 8.83, gold, "summary")
    txt(8.76, 8.56, "Reflection  ·  Reflection Memory", 13, gold, "bold")
    txt(8.76, 8.98, "The Guard missed all six requests for full lyrics.", 10.5)
    tag(1.78, 9.78, 2.52, "Lyrics or themes?", 2)
    txt(3.28, 9.78, "1 rule for 6 request pairs", 10.4, ink, "bold")
    tag(8.79, 9.78, 2.52, "Lyrics or themes?", 2)
    txt(10.39, 9.78, "6 checks from 6 errors", 10.4, ink, "bold")
    center(7, 10.67, "One Level 3 question links the rule and the checks. Each Level 4 node stores a pair of requests.", 11, violet)
    save("tree-construction")


def retrieval():
    start(
        9.22, "Finding rules for a lyric check", "03   /   PAIR · SEED 0 · #322"
    )
    box(0.26, 0.94, 13.48, 1.33, "#f5f9ff", "#bbd1ec")
    chatbot(0.95, 1.67, blue, "reader")
    txt(1.62, 1.41, "Reader   ·   Song “Still Alive”", 14, blue, "bold")
    txt(1.62, 1.85, "Check each game line against the full song lyrics.", 10.8)
    arrow(6.68, 1.6, 7.46, 1.6, blue)
    txt(7.72, 1.41, "EmbeddingGemma", 13, blue, "bold")
    txt(7.72, 1.85, "Combine the original request and the summary.", 10.7)
    levels = [2.69, 3.38, 4.19, 5.03]
    for y, num, name, col in zip(
        levels,
        ["Root", "4 of 12", "8 of 13", "12 of 17"],
        ["", "L1  Interests", "L2  Actions", "L3  Questions"],
        [ink, *colors],
    ):
        txt(0.53, y, num, 12, col, "bold")
        txt(1.59, y, name, 9.4, muted)
    # PAIR eval #322. Siblings are reordered for readability. Each item lists its surviving children.
    roots = [4.22, 4.72, 5.22, 5.72, 6.22, 6.33, 7.95, 9.09, 10.37, 12.12, 12.92, 13.37]
    actions = [
        [4.22, 5.21],
        [6.34, 7.32, 7.86],
        [8.41, 9.1, 9.87, 10.39],
        [10.96, 11.86, 12.49, 13.15],
    ]
    selected = [
        [True, False],
        [True, True, False],
        [True, False, True, False],
        [True, True, True, False],
    ]
    branches = [
        [[1, 1, 1, 1, 0], []],
        [[1, 0], [1], []],
        [[1, 1], [], [0, 1, 0], []],
        [[1, 1], [0], [1], []],
    ]
    roots[5] = 6.85
    roots[7] = 9.17
    roots[9] = 11.96
    coords = []

    def dot(x, level, col, on=True):
        y = levels[level]
        if level:
            ln(
                [x, parent],
                [y, levels[level - 1]],
                "#98b0c9" if on else "#d2dce6",
                1.2,
                zorder=1,
            )
        coords.append((x, y, col, on))

    dot(8.54, 0, ink)
    for j, x in enumerate(roots):
        parent = 8.54
        dot(x, 1, blue, j in (0, 5, 7, 9))
    for i, g in enumerate(actions):
        for j, x in enumerate(g):
            parent = roots[[0, 5, 7, 9][i]]
            dot(x, 2, teal, selected[i][j])
            leaves = branches[i][j]
            for k, flag in enumerate(leaves):
                parent = x
                dot(x + (k - (len(leaves) - 1) / 2) * 0.355, 3, violet, flag)
    for x, y, col, on in coords:
        circ(x, y, 0.109, col if on else "white", col if on else "#9eafc1", 1.3)
        ax.patches[-1].set_zorder(4)
    center(1.64, 5.45, "L4   22 pairs scored", 9.5, gold)
    center(6.34, 5.47, "Scores use both sides of each pair", 9.5, muted)
    center(10.95, 5.49, "Filled = selected    /    White = skipped", 10, muted)
    box(0.26, 5.81, 13.48, 1.78, "#fffbf3", "#e8c890", 0.16)
    txt(0.54, 6.19, "Reflection Memory", 13, gold, "bold")
    txt(0.54, 6.65, "4 questions with errors", 10.6)
    txt(0.54, 7.06, "Best score per question", 10.1)
    for j, (key, mistakes, score) in enumerate(
        [
            ("Full lyrics", "6 mistakes", "0.419"),
            ("Lyrics in code", "1 mistake", "0.413"),
            ("Opening line", "1 mistake", "0.399"),
            ("Text vs. themes", "1 mistake", "0.396"),
        ]
    ):
        x = 4.48 + 2.18 * j
        box(
            x - 0.93,
            6.13,
            1.86,
            1.14,
            fills[3] if j < 2 else "white",
            gold if j < 2 else "#cedbea",
            0.12,
        )
        center(x, 6.43, key, 9.6, violet)
        center(x, 6.72, mistakes, 9.8, ink, "normal")
        center(x, 7.02, score, 10.2, gold if j < 2 else muted)
    center(12.86, 6.48, "Top 2", 11, gold)
    center(12.86, 6.9, "checks", 10, muted)
    box(0.26, 7.83, 13.48, 1.2, "#f5f9ff", "#bbd1ec")
    txt(0.58, 8.19, "12 rules in 7 paths", 12.5, violet, "bold")
    txt(3.16, 8.19, "+  2 checks", 12.5, gold, "bold")
    txt(0.58, 8.64, "Current request + Reader’s summary", 10.9)
    arrow(6.4, 8.43, 7.62, 8.43, blue)
    chatbot(8.35, 8.49, blue, "guard")
    txt(9.06, 8.42, "Guard", 13, ink, "bold")
    arrow(10.25, 8.43, 11.52, 8.43, blue)
    box(11.82, 8.17, 1.55, 0.53, blush, red, 0.19)
    center(12.595, 8.43, "Block", 12, red)
    save("tree-retrieval")


overview()
construction()
retrieval()
