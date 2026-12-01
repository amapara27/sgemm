"""README diagrams -> assets/diagrams/<name>_<light|dark>.svg

  overview       the README hero: the RTX 3060 Ti memory hierarchy, how the best kernel tiles C, and the result
  ladder         the optimization steps, coloured by outcome
  naive_vs_best  where each value lives on its way to the math, naive kernel vs vectorized 2D blocktiling

usage: python assets/diagrams/make_diagrams.py        (standard library only)
Palette: neutral greys, one accent (NVIDIA green, as in the README badges) for registers / the math / the best
kernel, and red only for steps that got slower.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent
FONT = "DejaVu Sans, Verdana, Segoe UI, Helvetica, Arial, sans-serif"

# share of cuBLAS at 4096 x 4096 (scripts/benchmark); ponytail: hardcoded until the reprofile produces CSVs
SHARE = {"naive": 1.29, "coalesced": 9.46, "tiled": 12.66, "bt1d": 39.37, "bt2d": 79.27,
         "vectorized": 90.94, "warptiled": 87.68}

THEMES = {
    "light": dict(card="#fafafa", node="#171717", node_stroke="#171717", title="#fafafa", sub="#a3a3a3",
                  out_fill="#ffffff", out_stroke="#a3a3a3", out_title="#0a0a0a", out_sub="#737373",
                  arrow="#404040", legend="#525252", ink="#0a0a0a", muted="#737373", line="#e5e5e5",
                  strong="#171717"),
    "dark": dict(card="#0a0a0a", node="#262626", node_stroke="#262626", title="#fafafa", sub="#a3a3a3",
                 out_fill="#0a0a0a", out_stroke="#525252", out_title="#fafafa", out_sub="#a3a3a3",
                 arrow="#a3a3a3", legend="#a3a3a3", ink="#fafafa", muted="#a3a3a3", line="#262626",
                 strong="#e5e5e5"),
}
ACCENTS = {   # fill, title, subtitle, label text (light, dark)
    "accent": dict(fill="#76b900", title="#0a0a0a", sub="#1a2e05", label=("#4d7c0f", "#8fd400")),
    "red": dict(fill="#ef4444", title="#ffffff", sub="#fee2e2", label=("#dc2626", "#f87171")),
}
ACCENT = ACCENTS["accent"]["fill"]

W, H = 232, 72            # default node size
R = 12                    # corner radius
PAD = 44                  # card padding


# ---------------------------------------------------------------- primitives
def text(x, y, s, size, fill, anchor="start", weight="normal", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{extra}>{escape(s)}</text>')


def label_color(theme, accent):
    return ACCENTS[accent]["label"][0 if theme == "light" else 1]


def style(kind, theme):
    """(fill, stroke, title colour, subtitle colour, dash) for a node kind"""
    t = THEMES[theme]
    if kind == "dark":
        return t["node"], t["node_stroke"], t["title"], t["sub"], ""
    if kind in ("outline", "wip"):
        dash = ' stroke-dasharray="6 5"' if kind == "wip" else ""
        return t["out_fill"], t["out_stroke"], t["out_title"], t["out_sub"], dash
    a = ACCENTS[kind]
    return a["fill"], a["fill"], a["title"], a["sub"], ""


def box(x, y, title, sub, kind, theme, w=W, h=H):
    fill, stroke, tc, sc, dash = style(kind, theme)
    cx = x + w / 2
    return [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{R}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.5"{dash}/>',
            text(cx, y + h / 2 - 5, title, 15, tc, "middle", "700"),
            text(cx, y + h / 2 + 16, sub, 12, sc, "middle")]


def arrow(x1, y1, x2, y2, theme, dashed=False):
    dash = ' stroke-dasharray="5 5"' if dashed else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{THEMES[theme]["arrow"]}" stroke-width="1.75"'
            f'{dash} marker-end="url(#head)"/>')


def side_loop(x, y_from, y_to, out, theme):
    """arrow leaving a node's side at y_from, running `out` px sideways (negative = left), then up to y_to"""
    r, s = 10, 1 if out > 0 else -1
    d = (f"M{x},{y_from} H{x + out - s * r} Q{x + out},{y_from} {x + out},{y_from - r} "
         f"V{y_to + r} Q{x + out},{y_to} {x + out - s * r},{y_to} H{x + s * 6}")
    return (f'<path d="{d}" stroke="{THEMES[theme]["arrow"]}" stroke-width="1.75" fill="none" '
            f'marker-end="url(#head)"/>')


def swatch(kind, theme):
    fill, stroke, _, _, dash = style(kind, theme)
    return fill, stroke, dash.replace("6 5", "3 2")


def legend(items, cx, y, theme):
    """one centred row of (kind, label) swatches"""
    widths = [40 + 7.2 * len(lab) for _, lab in items]
    x, out = cx - sum(widths) / 2, []
    for (kind, lab), w in zip(items, widths):
        fill, stroke, dash = swatch(kind, theme)
        out.append(f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="4" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="1.5"{dash}/>')
        out.append(text(x + 22, y + 1, lab, 12.5, THEMES[theme]["legend"]))
        x += w
    return out


def card(w, h, theme, body):
    t = THEMES[theme]
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      f'font-family="{FONT}">',
                      '<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
                      f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
                      f'fill="{t["arrow"]}"/></marker></defs>',
                      f'<rect width="{w}" height="{h}" rx="14" fill="{t["card"]}"/>'] + body + ["</svg>"])


def panel_title(cx, title, sub, theme):
    t = THEMES[theme]
    return [text(cx, 52, title, 15, t["ink"], "middle", "bold"), text(cx, 72, sub, 12, t["muted"], "middle")]


# ---------------------------------------------------------------- ladder
def ladder(theme):
    gx, gy = 84, 78
    s = SHARE

    def pos(col, row):
        return PAD + col * (W + gx), PAD + row * (H + gy)

    steps = [   # col, row, title, subtitle, kind; a snake: left to right, then back
        (0, 0, "1 · Naive", f"{s['naive']}% of cuBLAS", "outline"),
        (1, 0, "2 · Coalesced", f"{s['coalesced']}% · {s['coalesced'] / s['naive']:.2f}×", "dark"),
        (2, 0, "3 · Tiled", f"{s['tiled']}% · {s['tiled'] / s['coalesced']:.2f}×", "dark"),
        (3, 0, "4 · 1D blocktiling", f"{s['bt1d']}% · {s['bt1d'] / s['tiled']:.2f}×", "dark"),
        (3, 1, "5 · 2D blocktiling", f"{s['bt2d']}% · {s['bt2d'] / s['bt1d']:.2f}×", "dark"),
        (2, 1, "6 · Vectorized", f"{s['vectorized']}% · {s['vectorized'] / s['bt2d']:.2f}×", "accent"),
        (1, 1, "7 · Warptiled", f"{s['warptiled']}% · {s['warptiled'] / s['vectorized']:.2f}×", "red"),
        (0, 1, "8 · Autotuned warptiling", "in progress", "wip"),
    ]
    body = []
    for col, row, title, sub, kind in steps:
        body += box(*pos(col, row), title, sub, kind, theme)
    for (c1, r1, *_), (c2, r2, *_) in zip(steps, steps[1:]):
        (ax, ay), (bx, by) = pos(c1, r1), pos(c2, r2)
        if ay == by:
            x1, x2 = (ax + W, bx - 6) if bx > ax else (ax, bx + W + 6)
            body.append(arrow(x1, ay + H / 2, x2, ay + H / 2, theme))
        else:
            body.append(arrow(ax + W / 2, ay + H, ax + W / 2, by - 6, theme))
    width = PAD * 2 + 4 * W + 3 * gx
    grid_h = 2 * H + gy
    body += legend([("outline", "Baseline"), ("dark", "Faster"), ("accent", "Best"), ("red", "Slower"),
                    ("wip", "In progress")], width / 2, PAD + grid_h + 40, theme)
    return card(width, PAD * 2 + grid_h + 52, theme, body)


# ---------------------------------------------------------------- naive vs best
def naive_vs_best(theme):
    t = THEMES[theme]
    W_, H_ = 1240, 840
    nw, top, step = 340, 110, 118                       # node width, first row, row pitch
    rows = [top + i * step for i in range(5)]           # global, shared, registers, math, C
    body = [f'<line x1="{W_ / 2}" y1="40" x2="{W_ / 2}" y2="{H_ - 70}" stroke="{t["line"]}" stroke-width="1"/>']

    def column(cx, nodes):
        x = cx - nw / 2
        for row, title, sub, kind in nodes:
            body.extend(box(x, rows[row], title, sub, kind, theme, w=nw))
        return x

    def down(cx, r1, r2, lab=None, accent="accent"):
        y1, y2 = rows[r1] + H, rows[r2] - 6
        body.append(arrow(cx, y1, cx, y2, theme))
        if lab:
            body.append(text(cx + 12, (y1 + y2) / 2 + 4, lab, 12, label_color(theme, accent), weight="bold"))

    def stat(cx, big, cap):
        body.append(text(cx, 712, big, 24, t["ink"], "middle", "bold"))
        body.append(text(cx, 734, cap, 11.5, t["muted"], "middle"))

    mid = H / 2
    red = label_color(theme, "red")
    # ---- naive: every multiply-add goes back to DRAM for its operands
    c1 = W_ / 4
    body += panel_title(c1, "Naive kernel", "one thread per element of C, operands straight from DRAM", theme)
    x1 = column(c1, [(0, "A and B", "global memory (DRAM)", "outline"),
                     (1, "Shared memory", "not used", "wip"),
                     (2, "Registers", "1 value of A, 1 value of B", "dark"),
                     (3, "1 multiply-add", "then both values are dropped", "accent"),
                     (4, "C", "1 element per thread, written once", "outline")])
    # global -> registers, routed round the unused shared memory on the left
    lx = x1 - 36
    body.append(f'<path d="M{x1},{rows[0] + mid} H{lx + 10} Q{lx},{rows[0] + mid} {lx},{rows[0] + mid + 10} '
                f'V{rows[2] + mid - 10} Q{lx},{rows[2] + mid} {lx + 10},{rows[2] + mid} H{x1 - 6}" '
                f'stroke="{t["arrow"]}" stroke-width="1.75" fill="none" marker-end="url(#head)"/>')
    ly = (rows[0] + rows[2]) / 2 + mid
    body.append(text(lx - 12, ly, "a[row][k], b[k][col]", 12, red, "middle", "bold",
                     f' transform="rotate(-90 {lx - 12} {ly})"'))
    down(c1, 2, 3)
    down(c1, 3, 4, "after 4,096 steps")
    rx = x1 + nw
    body.append(side_loop(rx, rows[3] + mid, rows[0] + mid, 36, theme))
    for i, line in enumerate(["next k:", "back to", "DRAM"]):
        body.append(text(rx + 48, rows[1] + mid + 30 + i * 16, line, 12, red, weight="bold"))
    stat(c1 - 100, "2", "global loads per multiply-add")
    stat(c1 + 100, f"{SHARE['naive']}%", "of cuBLAS")

    # ---- best: each level reuses what the level above handed it
    c2 = 3 * W_ / 4
    body += panel_title(c2, "Best kernel: vectorized 2D blocktiling",
                        "256 threads per 128 × 128 tile of C, staged on chip", theme)
    x2 = column(c2, [(0, "A and B", "global memory (DRAM)", "outline"),
                     (1, "Shared memory", "128 × 8 of A (transposed), 8 × 128 of B", "dark"),
                     (2, "Registers", "8 values of A, 8 of B per thread", "dark"),
                     (3, "Outer product", "64 multiply-adds per thread", "accent"),
                     (4, "C", "8 × 8 per thread, float4 stores", "outline")])
    down(c2, 0, 1, "float4, once per block")
    down(c2, 1, 2, "16 reads per thread")
    down(c2, 2, 3)
    down(c2, 3, 4, "after 512 slices")
    acc = label_color(theme, "accent")
    body.append(side_loop(x2, rows[3] + mid, rows[2] + mid, -36, theme))
    for i, line in enumerate(["next", "column", "(8×)"]):
        body.append(text(x2 - 48, rows[2] + mid + 46 + i * 16, line, 12, acc, "end", "bold"))
    rx = x2 + nw
    body.append(side_loop(rx, rows[3] + mid, rows[1] + mid, 36, theme))
    for i, line in enumerate(["next slice", "of K", "(512×)"]):
        body.append(text(rx + 48, rows[2] + mid + 6 + i * 16, line, 12, acc, weight="bold"))
    stat(c2 - 100, "1/64", "global loads per multiply-add")
    stat(c2 + 100, f"{SHARE['vectorized']}%", "of cuBLAS")

    body += legend([("outline", "Global memory"), ("dark", "On chip: shared memory, registers"),
                    ("accent", "The math"), ("wip", "Not used")], W_ / 2, H_ - 52, theme)
    body.append(text(PAD, H_ - 18, "Loads count float values requested from global memory, before any caching. "
                     "4096 × 4096 × 4096, so K = 4,096 and the best kernel steps through K in 512 slices of 8.",
                     11, t["muted"]))
    return card(W_, H_, theme, body)


# ---------------------------------------------------------------- overview
def overview(theme):
    t = THEMES[theme]
    light = theme == "light"
    W_, H_ = 1560, 600
    sep1, sep2 = 540, 1090
    c1, c2, c3 = sep1 / 2, (sep1 + sep2) / 2, (sep2 + W_) / 2
    body = [f'<line x1="{x}" y1="40" x2="{x}" y2="{H_ - 50}" stroke="{t["line"]}" stroke-width="1"/>'
            for x in (sep1, sep2)]

    # ---- panel 1: memory hierarchy, one triangle sliced into tiers; closer to the math = stronger
    body += panel_title(c1, "Where the bytes live", "RTX 3060 Ti · 38 SMs", theme)
    dark_ink, white = "#0a0a0a", "#fafafa"
    tiers = [  # fill, ink, height, name, where, capacity, note
        (ACCENT, dark_ink, 124, "Registers", "on chip", "256 KB per SM", "private to one thread"),
        (t["strong"], white if light else dark_ink, 82, "Shared + L1", "on chip", "128 KB per SM",
         "shared by one block"),
        ("#737373", white, 82, "L2 cache", "on chip", "4 MB", "shared by every SM"),
        ("#d4d4d4" if light else "#333333", dark_ink if light else white, 82, "GDDR6", "off chip",
         "8 GB · 448 GB/s", "global memory"),
    ]
    cx, top, slope, gap = 215, 104, 0.42, 8
    y0 = top
    for i, (fill, ink, th, name, where, cap, note) in enumerate(tiers):
        y1 = y0 + th
        hw0, hw1 = slope * (y0 - top), slope * (y1 - top)
        body.append(f'<path d="M{cx - hw0},{y0} L{cx + hw0},{y0} L{cx + hw1},{y1} L{cx - hw1},{y1} Z" '
                    f'fill="{fill}"/>')
        ty = y1 - 32 if i == 0 else y0 + th / 2            # the apex tier is narrow up top: label low
        body.append(text(cx, ty - 2, name, 12.5 if i == 0 else 14, ink, "middle", "bold"))
        body.append(text(cx, ty + 15, where, 11, ink, "middle"))
        my = y0 + th / 2 if i else y1 - 34
        edge = cx + slope * (my - top)
        lx = cx + hw1 + 18
        body.append(f'<line x1="{edge + 6}" y1="{my}" x2="{lx - 6}" y2="{my}" stroke="{t["line"]}" '
                    f'stroke-width="1.5"/>')
        body.append(text(lx, my - 2, cap, 14, t["ink"], weight="bold"))
        body.append(text(lx, my + 16, note, 11.5, t["muted"]))
        y0 = y1 + gap

    # ---- panel 2: how the best kernel tiles C (not to scale)
    body += panel_title(c2, "How the best kernel tiles C", "each block owns a tile of C and walks along K", theme)
    ax = sep1 + 80                                       # A's left edge
    cxs, cys, cs = ax + 100, 210, 240                    # C square
    bys = 120                                            # B's top edge
    soft = f'fill="{ACCENT}" fill-opacity="0.14"'
    slice_ = f'fill="{t["strong"]}"'
    outline = f'fill="{t["out_fill"]}" stroke="{t["out_stroke"]}" stroke-width="1.5"'
    body.append(f'<rect x="{ax}" y="{cys}" width="60" height="{cs}" {outline}/>')
    body.append(f'<rect x="{cxs}" y="{bys}" width="{cs}" height="60" {outline}/>')
    body.append(f'<rect x="{cxs}" y="{cys}" width="{cs}" height="{cs}" {outline}/>')
    for i in range(1, 4):                                # 4 x 4 block tiles
        p = i * cs / 4
        body.append(f'<line x1="{cxs + p}" y1="{cys}" x2="{cxs + p}" y2="{cys + cs}" stroke="{t["line"]}"/>')
        body.append(f'<line x1="{cxs}" y1="{cys + p}" x2="{cxs + cs}" y2="{cys + p}" stroke="{t["line"]}"/>')
    bx, by, b = cxs + 120, cys + 60, 60                  # the highlighted block tile
    body.append(f'<rect x="{ax}" y="{by}" width="60" height="{b}" {soft}/>')
    body.append(f'<rect x="{ax + 16}" y="{by}" width="12" height="{b}" {slice_}/>')
    body.append(f'<rect x="{bx}" y="{bys}" width="{b}" height="60" {soft}/>')
    body.append(f'<rect x="{bx}" y="{bys + 16}" width="{b}" height="12" {slice_}/>')
    body.append(f'<rect x="{bx}" y="{by}" width="{b}" height="{b}" {soft} stroke="{ACCENT}" stroke-width="2" '
                f'stroke-dasharray="5 3"/>')
    for i in range(1, 4):                                # thread tiles inside it
        p = i * b / 4
        body.append(f'<line x1="{bx + p}" y1="{by}" x2="{bx + p}" y2="{by + b}" stroke="{ACCENT}" '
                    f'stroke-opacity="0.45"/>')
        body.append(f'<line x1="{bx}" y1="{by + p}" x2="{bx + b}" y2="{by + p}" stroke="{ACCENT}" '
                    f'stroke-opacity="0.45"/>')
    body.append(f'<rect x="{bx + 15}" y="{by + 15}" width="15" height="15" fill="{ACCENT}"/>')
    body.append(text(ax + 30, cys - 10, "A", 14, t["ink"], "middle", "bold"))
    body.append(text(cxs - 12, bys + 35, "B", 14, t["ink"], "end", "bold"))
    body.append(text(cxs + cs + 14, cys + cs / 2 + 5, "C", 14, t["ink"], weight="bold"))
    body.append(arrow(ax + 4, cys + cs + 16, ax + 54, cys + cs + 16, theme))
    body.append(text(ax + 30, cys + cs + 34, "along K", 11.5, t["muted"], "middle", "bold"))
    body.append(arrow(cxs + cs + 14, bys + 4, cxs + cs + 14, bys + 54, theme))
    body.append(text(cxs + cs + 24, bys + 34, "along K", 11.5, t["muted"], weight="bold"))
    for i, (sw, lab) in enumerate([(f'fill="{ACCENT}"', "one thread's 8 × 8 tile, in registers"),
                                   (slice_, "128 × 8 and 8 × 128 slices, in shared memory"),
                                   (f'{soft} stroke="{ACCENT}" stroke-width="1.5" stroke-dasharray="3 2"',
                                    "one block's 128 × 128 tile of C")]):
        y = 510 + i * 22
        body.append(f'<rect x="{ax}" y="{y - 11}" width="14" height="14" rx="3" {sw}/>')
        body.append(text(ax + 22, y + 1, lab, 12.5, t["legend"]))

    # ---- panel 3: share of cuBLAS
    body += panel_title(c3, "What it buys", "4096 × 4096 fp32 SGEMM, share of cuBLAS", theme)
    bars = [("Naive", "kernel", SHARE["naive"], "#737373"),
            ("Best", "kernel", SHARE["vectorized"], ACCENT), ("cuBLAS", "cublasSgemm", 100.0, t["strong"])]
    base, max_h, bw, gap = 450, 300, 72, 46
    x3 = c3 - (3 * bw + 2 * gap) / 2
    for i, (l1, l2, pct, fill) in enumerate(bars):
        h = max(3, max_h * pct / 100)
        bx = x3 + i * (bw + gap)
        body.append(f'<rect x="{bx}" y="{base - h}" width="{bw}" height="{h}" rx="5" fill="{fill}"/>')
        body.append(text(bx + bw / 2, base - h - 10, f"{pct:g}%", 14, t["ink"], "middle", "bold"))
        body.append(text(bx + bw / 2, base + 22, l1, 12, t["ink"], "middle", "bold"))
        body.append(text(bx + bw / 2, base + 38, l2, 11.5, t["muted"], "middle"))
    body.append(f'<line x1="{x3 - 10}" y1="{base}" x2="{x3 + 3 * bw + 2 * gap + 10}" y2="{base}" '
                f'stroke="{t["line"]}" stroke-width="1.5"/>')
    body.append(text(c3, base + 76, f"{SHARE['vectorized'] / SHARE['naive']:.0f}× faster than naive, "
                     "same arithmetic", 12, t["ink"], "middle", "bold"))
    body.append(text(PAD, H_ - 18, "Capacities are hardware figures for the RTX 3060 Ti. Tiles in the middle panel "
                     "are not to scale. Shares of cuBLAS are measured (scripts/benchmark).", 11, t["muted"]))
    return card(W_, H_, theme, body)


def main():
    for name, fn in (("overview", overview), ("ladder", ladder), ("naive_vs_best", naive_vs_best)):
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(fn(theme))
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
