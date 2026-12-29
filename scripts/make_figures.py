#!/usr/bin/env python3
"""Generate 4 museum-grade light-mode publication SVG + tight-cropped retina PNG figures
matching hassamgani.com/public/blog/waiter/fig-*.svg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FONT = "ui-monospace,SFMono-Regular,Menlo,monospace"
VERM = "#b83a1b"
COBA = "#2b62a0"
INK = "#222222"
SUB = "#555555"
MUTE = "#888888"
GRID = "#e6e6e6"
AXIS = "#cccccc"
GRAY = "#9aa0a6"

MODELS = [
    ("llama8b", "Llama-3.1-8B"),
    ("qwen7b", "Qwen2.5-7B"),
    ("qwen14b", "Qwen2.5-14B"),
    ("mistral7b", "Mistral-7B-v0.3"),
]


def load_reports():
    out = {}
    for key, label in MODELS:
        p = RES_DIR / key / "report.json"
        if p.exists():
            out[key] = (label, json.loads(p.read_text()))
    return out


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_fig1_dissociation(reports: dict) -> str:
    W, H = 780, 466
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" font-size="10.5">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="195" y="14" width="11" height="11" rx="2" fill="{VERM}"/>',
        f'<text x="211" y="23.5" fill="{INK}" font-size="11">TriviaQA (factual memory, n=200)</text>',
        f'<rect x="462" y="14" width="11" height="11" rx="2" fill="{COBA}"/>',
        f'<text x="478" y="23.5" fill="{INK}" font-size="11">GSM8K (math reasoning, n=150)</text>',
    ]
    conds = [
        ("base", "Base"),
        ("lesion_memory", "-Memory"),
        ("lesion_math", "-Math"),
        ("random_ctrl_memory", "Rand(-Mem)"),
        ("random_ctrl_math", "Rand(-Math)"),
    ]
    for idx, (key, label) in enumerate(MODELS):
        if key not in reports:
            continue
        _, r = reports[key]
        h2 = r["heldout_2x2"]
        col, row = idx % 2, idx // 2
        ox = 18 + col * 382
        oy = 44 + row * 206
        pw = 360
        bx0 = ox + 84
        bw = 224
        by0 = oy + 30

        lm, lmath = h2["lesion_memory"], h2["lesion_math"]
        subtitle = f"-Mem {lm['pct_mlp_neurons']:.1f}%M/{lm['pct_attn_heads']:.1f}%H · -Math {lmath['pct_mlp_neurons']:.1f}%M/{lmath['pct_attn_heads']:.1f}%H"
        svg.append(f'<text x="{ox + 4}" y="{oy + 12}" fill="{INK}" font-weight="700" font-size="11.5">{esc(label)}</text>')
        svg.append(f'<text x="{ox + pw - 2}" y="{oy + 12}" text-anchor="end" fill="{MUTE}" font-size="8.6">{esc(subtitle)}</text>')

        for tick in (0, 25, 50, 75, 100):
            gx = bx0 + bw * (tick / 100.0)
            svg.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{by0 - 4}" y2="{by0 + 138}" stroke="{GRID}"/>')
            svg.append(f'<text x="{gx:.1f}" y="{by0 + 151}" text-anchor="middle" fill="{MUTE}" font-size="8.8">{tick}%</text>')
        svg.append(f'<line x1="{bx0}" x2="{bx0}" y1="{by0 - 4}" y2="{by0 + 138}" stroke="{AXIS}"/>')

        for ci, (ck, clabel) in enumerate(conds):
            v = h2[ck]
            tr, gs = 100.0 * v["trivia_acc"], 100.0 * v["gsm8k_acc"]
            y_top = by0 + ci * 27.5
            is_rand = ck.startswith("random")
            fill_tr = "#e4a89a" if is_rand else VERM
            fill_gs = "#9bb6d6" if is_rand else COBA
            lbl_fill = MUTE if is_rand else INK
            lbl_wt = "400" if is_rand else ("700" if ck.startswith("lesion") else "600")
            svg.append(f'<text x="{bx0 - 7}" y="{y_top + 13}" text-anchor="end" fill="{lbl_fill}" font-weight="{lbl_wt}" font-size="9.5">{esc(clabel)}</text>')
            w_tr = max(1.5, bw * (tr / 100.0))
            svg.append(f'<rect x="{bx0}" y="{y_top + 1:.1f}" width="{w_tr:.1f}" height="8.5" rx="1.5" fill="{fill_tr}"/>')
            svg.append(f'<text x="{bx0 + w_tr + 4:.1f}" y="{y_top + 8.5:.1f}" fill="{SUB}" font-size="8.8">{tr:.1f}%</text>')
            w_gs = max(1.5, bw * (gs / 100.0))
            svg.append(f'<rect x="{bx0}" y="{y_top + 11:.1f}" width="{w_gs:.1f}" height="8.5" rx="1.5" fill="{fill_gs}"/>')
            svg.append(f'<text x="{bx0 + w_gs + 4:.1f}" y="{y_top + 18.5:.1f}" fill="{SUB}" font-size="8.8">{gs:.1f}%</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def make_fig2_dose_response(reports: dict) -> str:
    W, H = 760, 276
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" font-size="10.5">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    primary_key = "llama8b" if "llama8b" in reports else "qwen7b"
    secondary_key = "qwen14b" if "qwen14b" in reports else None

    panels = [
        ("memory_dial", "(a) Scaling the Memory circuit", 56),
        ("math_dial", "(b) Scaling the Math circuit", 430),
    ]
    scales = [-0.25, 0.0, 0.25, 0.50, 0.75, 1.0]

    for dial_key, title, x0 in panels:
        pw, y0, y1 = 286, 46, 210
        svg.append(f'<text x="{x0}" y="23" fill="{INK}" font-weight="700" font-size="11.5">{esc(title)}</text>')
        for tick in (0, 25, 50, 75, 100):
            gy = y1 - (y1 - y0) * (tick / 100.0)
            svg.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{GRID}"/>')
            svg.append(f'<text x="{x0 - 8}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{MUTE}" font-size="9.5">{tick}%</text>')

        x_base = x0 + pw * (0.25 / 1.25)
        svg.append(f'<line x1="{x_base:.1f}" x2="{x_base:.1f}" y1="{y0}" y2="{y1}" stroke="#d8d8d8" stroke-dasharray="3,3"/>')
        for sc in scales:
            gx = x0 + pw * ((sc + 0.25) / 1.25)
            svg.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{y1}" y2="{y1 + 4}" stroke="{AXIS}"/>')
            lbl = "Base" if sc == 0.0 else (f"{sc:+.2f}" if sc < 0 else f"{sc:.2f}")
            svg.append(f'<text x="{gx:.1f}" y="{y1 + 16}" text-anchor="middle" fill="{MUTE}" font-size="9">{lbl}</text>')
        svg.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y1}" y2="{y1}" stroke="{AXIS}"/>')
        svg.append(f'<text x="{x0 + pw / 2:.1f}" y="{y1 + 33}" text-anchor="middle" fill="{SUB}" font-size="9.8">Lesion scale (-0.25 boost to 1.00 ablation)</text>')

        for mkey, dash, sw in [(primary_key, "", 2.3), (secondary_key, "5,3.5", 1.7)]:
            if not mkey or mkey not in reports:
                continue
            rows = sorted(reports[mkey][1]["dose_response"][dial_key], key=lambda d: d["scale"])
            pts_tr = [(x0 + pw * ((row["scale"] + 0.25) / 1.25), y1 - (y1 - y0) * row["val_trivia"], row) for row in rows]
            pts_gs = [(x0 + pw * ((row["scale"] + 0.25) / 1.25), y1 - (y1 - y0) * row["val_gsm8k"], row) for row in rows]
            da = f' stroke-dasharray="{dash}"' if dash else ""
            svg.append(f'<polyline fill="none" stroke="{VERM}" stroke-width="{sw}"{da} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_tr) + '"/>')
            svg.append(f'<polyline fill="none" stroke="{COBA}" stroke-width="{sw}"{da} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_gs) + '"/>')
            if not dash:
                for gx, ytr, row in pts_tr:
                    r_dot = 3.8 if row["scale"] in (0.0, 1.0) else 2.6
                    svg.append(f'<circle cx="{gx:.1f}" cy="{ytr:.1f}" r="{r_dot}" fill="{VERM if row["scale"] in (0.0, 1.0) else "#ffffff"}" stroke="{VERM}" stroke-width="1.8"/>')
                for gx, ygs, row in pts_gs:
                    r_dot = 3.8 if row["scale"] in (0.0, 1.0) else 2.6
                    svg.append(f'<circle cx="{gx:.1f}" cy="{ygs:.1f}" r="{r_dot}" fill="{COBA if row["scale"] in (0.0, 1.0) else "#ffffff"}" stroke="{COBA}" stroke-width="1.8"/>')
                gx_e, ytr_e, r_e = pts_tr[-1]
                _, ygs_e, _ = pts_gs[-1]
                svg.append(f'<text x="{gx_e + 6:.1f}" y="{ytr_e + 3:.1f}" fill="{VERM}" font-weight="600" font-size="9.2">{100*r_e["val_trivia"]:.0f}%</text>')
                svg.append(f'<text x="{gx_e + 6:.1f}" y="{ygs_e + 3:.1f}" fill="{COBA}" font-weight="600" font-size="9.2">{100*r_e["val_gsm8k"]:.0f}%</text>')

    p_lbl = reports[primary_key][0]
    s_lbl = reports[secondary_key][0] if secondary_key and secondary_key in reports else ""
    ly = 264
    svg.append(f'<line x1="56" x2="74" y1="{ly - 3}" y2="{ly - 3}" stroke="{VERM}" stroke-width="2.3"/>')
    svg.append(f'<text x="80" y="{ly}" fill="{INK}" font-size="9.5">TriviaQA ({esc(p_lbl)})</text>')
    svg.append(f'<line x1="234" x2="252" y1="{ly - 3}" y2="{ly - 3}" stroke="{COBA}" stroke-width="2.3"/>')
    svg.append(f'<text x="258" y="{ly}" fill="{INK}" font-size="9.5">GSM8K ({esc(p_lbl)})</text>')
    if s_lbl:
        svg.append(f'<line x1="414" x2="432" y1="{ly - 3}" y2="{ly - 3}" stroke="{VERM}" stroke-width="1.8" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="438" y="{ly}" fill="{SUB}" font-size="9.5">TriviaQA ({esc(s_lbl)})</text>')
        svg.append(f'<line x1="588" x2="606" y1="{ly - 3}" y2="{ly - 3}" stroke="{COBA}" stroke-width="1.8" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="612" y="{ly}" fill="{SUB}" font-size="9.5">GSM8K ({esc(s_lbl)})</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def make_fig3_anatomy(reports: dict) -> str:
    W, H = 780, 424
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" font-size="10">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="135" y="13" width="11" height="11" rx="2" fill="{VERM}"/>',
        f'<text x="151" y="22.5" fill="{INK}" font-size="10.5">Memory circuit share per layer (above axis)</text>',
        f'<rect x="448" y="13" width="11" height="11" rx="2" fill="{COBA}"/>',
        f'<text x="464" y="22.5" fill="{INK}" font-size="10.5">Math circuit share per layer (below axis)</text>',
    ]
    for idx, (key, label) in enumerate(MODELS):
        if key not in reports:
            continue
        _, r = reports[key]
        L = r["num_layers"]
        anat = r["layer_anatomy"]
        col, row = idx % 2, idx // 2
        ox = 48 + col * 376
        oy = 46 + row * 182
        pw, half_h = 330, 56
        y_mid = oy + 26 + half_h

        mem_tot = max(1, sum(a["n_selected_mem_mlp"] + 20 * a["n_selected_mem_heads"] for a in anat))
        math_tot = max(1, sum(a["n_selected_math_mlp"] + 20 * a["n_selected_math_heads"] for a in anat))
        mem_shares = [(a["n_selected_mem_mlp"] + 20 * a["n_selected_mem_heads"]) / mem_tot for a in anat]
        math_shares = [(a["n_selected_math_mlp"] + 20 * a["n_selected_math_heads"]) / math_tot for a in anat]
        ymax = max(0.14, max(mem_shares), max(math_shares))

        ov = r["overlap_stats"]
        svg.append(f'<text x="{ox}" y="{oy + 11}" fill="{INK}" font-weight="700" font-size="11">{esc(label)} ({L}L)</text>')
        svg.append(f'<text x="{ox + pw}" y="{oy + 11}" text-anchor="end" fill="{MUTE}" font-size="8.6">Jaccard {ov["raw_top2pct_mlp_jaccard"]:.2f} · 0% overlap</text>')

        for frac in (-0.5, 0.5):
            gy = y_mid - frac * 2 * half_h * 0.85
            svg.append(f'<line x1="{ox}" x2="{ox + pw}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{GRID}"/>')
        svg.append(f'<line x1="{ox}" x2="{ox + pw}" y1="{y_mid:.1f}" y2="{y_mid:.1f}" stroke="{AXIS}" stroke-width="1.2"/>')

        bar_w = max(2.2, (pw / L) * 0.76)
        step = pw / L
        for l in range(L):
            bx = ox + l * step + (step - bar_w) / 2
            hm = (mem_shares[l] / ymax) * (half_h - 4)
            hmath = (math_shares[l] / ymax) * (half_h - 4)
            if hm > 0.4:
                svg.append(f'<rect x="{bx:.1f}" y="{y_mid - hm:.1f}" width="{bar_w:.1f}" height="{hm:.1f}" fill="{VERM}" opacity="0.92"/>')
            if hmath > 0.4:
                svg.append(f'<rect x="{bx:.1f}" y="{y_mid:.1f}" width="{bar_w:.1f}" height="{hmath:.1f}" fill="{COBA}" opacity="0.92"/>')

        for frac, tlbl in [(0.0, "L0"), (0.25, f"L{L//4}"), (0.5, f"L{L//2}"), (0.75, f"L{(3*L)//4}"), (1.0, f"L{L-1}")]:
            tx = ox + frac * pw
            svg.append(f'<text x="{tx:.1f}" y="{y_mid + half_h + 13:.1f}" text-anchor="middle" fill="{MUTE}" font-size="8.8">{tlbl}</text>')
        svg.append(f'<text x="{ox - 7}" y="{y_mid - half_h * 0.55:.1f}" text-anchor="end" fill="{VERM}" font-size="8.5">Mem</text>')
        svg.append(f'<text x="{ox - 7}" y="{y_mid + half_h * 0.65:.1f}" text-anchor="end" fill="{COBA}" font-size="8.5">Math</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def make_fig4_controls(reports: dict) -> str:
    W, H = 824, 294
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" font-size="10">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="24" y="23" fill="{INK}" font-weight="700" font-size="11">(a) Targeted vs. random control (Δ pp)</text>',
        f'<text x="434" y="23" fill="{INK}" font-weight="700" font-size="11">(b) English prose NLL ratio (Base = 1.00)</text>',
    ]
    x0, y0, pw, ph = 114, 44, 272, 186
    lo, hi = -108.0, 4.0
    x_zero = x0 + pw * ((0.0 - lo) / (hi - lo))
    for tick in (-100, -80, -60, -40, -20, 0):
        gx = x0 + pw * ((tick - lo) / (hi - lo))
        svg.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{y0}" y2="{y0 + ph}" stroke="{GRID}"/>')
        svg.append(f'<text x="{gx:.1f}" y="{y0 + ph + 14}" text-anchor="middle" fill="{MUTE}" font-size="8.8">{tick}</text>')
    svg.append(f'<line x1="{x_zero:.1f}" x2="{x_zero:.1f}" y1="{y0}" y2="{y0 + ph}" stroke="{AXIS}" stroke-width="1.2"/>')

    row_h = ph / len(MODELS)
    for idx, (key, label) in enumerate(MODELS):
        if key not in reports:
            continue
        h2 = reports[key][1]["heldout_2x2"]
        yc = y0 + idx * row_h + 5
        svg.append(f'<text x="{x0 - 10}" y="{yc + 21}" text-anchor="end" fill="{INK}" font-weight="600" font-size="9.5">{esc(label)}</text>')
        bars = [
            (h2["lesion_memory"]["trivia_delta_pp"], VERM, 0, True),
            (h2["random_ctrl_memory"]["trivia_delta_pp"], "#e4a89a", 9, False),
            (h2["lesion_math"]["gsm8k_delta_pp"], COBA, 20, True),
            (h2["random_ctrl_math"]["gsm8k_delta_pp"], "#9bb6d6", 29, False),
        ]
        for val, col, dy, show_lbl in bars:
            vc = max(lo, min(hi, val))
            xb = x0 + pw * ((min(0.0, vc) - lo) / (hi - lo))
            wb = max(1.5, abs(vc) / (hi - lo) * pw)
            svg.append(f'<rect x="{xb:.1f}" y="{yc + dy:.1f}" width="{wb:.1f}" height="7.5" rx="1.2" fill="{col}"/>')
            if show_lbl:
                svg.append(f'<text x="{xb - 3:.1f}" y="{yc + dy + 6.8:.1f}" text-anchor="end" fill="{col}" font-weight="600" font-size="8.2">{val:+.1f}</text>')

    bx0, by0, bpw, bph = 532, 44, 240, 186
    nlo, nhi = 0.93, 1.13
    x_one = bx0 + bpw * ((1.00 - nlo) / (nhi - nlo))
    for tick in (0.94, 0.98, 1.00, 1.04, 1.08, 1.12):
        gx = bx0 + bpw * ((tick - nlo) / (nhi - nlo))
        svg.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{by0}" y2="{by0 + bph}" stroke="{GRID}"/>')
        svg.append(f'<text x="{gx:.1f}" y="{by0 + bph + 14}" text-anchor="middle" fill="{MUTE}" font-size="8.6">{tick:.2f}</text>')
    svg.append(f'<line x1="{x_one:.1f}" x2="{x_one:.1f}" y1="{by0}" y2="{by0 + bph}" stroke="{INK}" stroke-dasharray="3,3" stroke-width="1.1"/>')

    for idx, (key, label) in enumerate(MODELS):
        if key not in reports:
            continue
        h2 = reports[key][1]["heldout_2x2"]
        yc = by0 + idx * row_h + 21
        svg.append(f'<text x="{bx0 - 10}" y="{yc + 3}" text-anchor="end" fill="{INK}" font-weight="600" font-size="9.5">{esc(label)}</text>')
        for ck, fill, dy in [
            ("lesion_memory", VERM, -9),
            ("lesion_math", COBA, 2),
            ("random_ctrl_memory", GRAY, 12),
        ]:
            val = min(nhi, max(nlo, h2[ck]["nll_ratio"]))
            px = bx0 + bpw * ((val - nlo) / (nhi - nlo))
            svg.append(f'<line x1="{x_one:.1f}" x2="{px:.1f}" y1="{yc + dy:.1f}" y2="{yc + dy:.1f}" stroke="{fill}" stroke-width="2.2"/>')
            svg.append(f'<circle cx="{px:.1f}" cy="{yc + dy:.1f}" r="3.5" fill="{fill}"/>')
            if ck != "random_ctrl_memory":
                tx = px + 6 if px >= x_one else px - 6
                anc = "start" if px >= x_one else "end"
                svg.append(f'<text x="{tx:.1f}" y="{yc + dy + 3:.1f}" text-anchor="{anc}" fill="{fill}" font-size="8.3">{h2[ck]["nll_ratio"]:.3f}</text>')

    ly = 278
    svg.append(f'<rect x="24" y="{ly - 8}" width="9" height="8" rx="1.2" fill="{VERM}"/>')
    svg.append(f'<text x="37" y="{ly}" fill="{INK}" font-size="8.8">-Memory (Trivia Δ / Prose)</text>')
    svg.append(f'<rect x="196" y="{ly - 8}" width="9" height="8" rx="1.2" fill="#e4a89a"/>')
    svg.append(f'<text x="209" y="{ly}" fill="{SUB}" font-size="8.8">Rand(-Mem)</text>')
    svg.append(f'<rect x="286" y="{ly - 8}" width="9" height="8" rx="1.2" fill="{COBA}"/>')
    svg.append(f'<text x="299" y="{ly}" fill="{INK}" font-size="8.8">-Math (GSM8K Δ / Prose)</text>')
    svg.append(f'<rect x="448" y="{ly - 8}" width="9" height="8" rx="1.2" fill="#9bb6d6"/>')
    svg.append(f'<text x="461" y="{ly}" fill="{SUB}" font-size="8.8">Rand(-Math)</text>')
    svg.append(f'<circle cx="552" cy="{ly - 4}" r="3.4" fill="{GRAY}"/>')
    svg.append(f'<text x="561" y="{ly}" fill="{SUB}" font-size="8.8">Random prose NLL</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def render_svg_to_png(svg_path: Path, png_path: Path):
    """Render SVG via qlmanage at high res (2200px) and auto-trim white border cleanly with 36px margin."""
    subprocess.run(["qlmanage", "-t", "-s", "2200", "-o", str(png_path.parent), str(svg_path)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ql_out = png_path.parent / f"{svg_path.name}.png"
    img = Image.open(ql_out).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox:
        pad = 36
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(img.width, bbox[2] + pad)
        y1 = min(img.height, bbox[3] + pad)
        img = img.crop((x0, y0, x1, y1))
    img.save(png_path, optimize=True)
    ql_out.unlink(missing_ok=True)


def main():
    reports = load_reports()
    figs = [
        ("fig-dissociation", make_fig1_dissociation(reports)),
        ("fig-dose-response", make_fig2_dose_response(reports)),
        ("fig-anatomy", make_fig3_anatomy(reports)),
        ("fig-controls", make_fig4_controls(reports)),
    ]
    for name, content in figs:
        sp = FIG_DIR / f"{name}.svg"
        pp = FIG_DIR / f"{name}.png"
        sp.write_text(content, encoding="utf-8")
        render_svg_to_png(sp, pp)
        im = Image.open(pp)
        print(f"Wrote {sp.name} and {pp.name} ({im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    main()
