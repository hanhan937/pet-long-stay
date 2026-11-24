"""Animated and styled pieces of the app (used by app/app.py).

- component(): an HTML template from app/components/ with its data filled in, shown in
  an iframe. herd.html (three.js) draws every past animal; river.html (d3) draws 12
  years of intakes. Their data files are in app/static/ (src/build_app_visuals.py).
- dial_html(): the risk dial (SVG + CSS animation, no script).
- kennel_cards_html(): the Weekly list's top animals as kennel cards.
"""

import html
import json
import math
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
COMPONENTS = APP_DIR / "components"
STATIC = APP_DIR / "static"

LEVEL_COLOR = {"Low": "#5f8a68", "Medium": "#d99023", "High": "#b8352f"}
# A flag sends extra help (promotion, foster), so the levels are worded as help, not as a
# judgement of the animal (see docs/model_results.md, "Groups").
LEVEL_HEADLINE = {"High": "Needs extra help now", "Medium": "Worth watching",
                  "Low": "Likely to move on"}


def _template(name):   # small files; read each time so edits show up
    return (COMPONENTS / name).read_text(encoding="utf-8")


def component(name, payload, height):
    page = (_template(name).replace("__PAYLOAD__", json.dumps(payload))
            .replace("__HEIGHT__", str(int(height))))
    components.html(page, height=height + 40, scrolling=False)


@st.cache_data(show_spinner=False)
def herd_info():
    return json.loads((STATIC / "herd.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def river_data():
    return json.loads((STATIC / "river.json").read_text(encoding="utf-8"))


def show_html(markup):
    """Raw HTML with its <style> and <svg> kept. st.html strips both in this Streamlit
    version, st.markdown does not; lines are flattened so Markdown never reads indented
    HTML as a code block."""
    flat = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def herd_ready():
    return (STATIC / "herd.bin").exists() and (STATIC / "herd.json").exists()


# ----------------------------------------------------------------------
# Risk dial: sqrt scale, the same scale as the animal field, so low scores are readable.
def _pt(cx, cy, r, v):
    a = math.pi * (1 - math.sqrt(max(0.0, min(1.0, v))))
    return cx + r * math.cos(a), cy - r * math.sin(a)


def _arc(cx, cy, r, v0, v1):
    x0, y0 = _pt(cx, cy, r, v0)
    x1, y1 = _pt(cx, cy, r, v1)
    return f"M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}"


def dial_html(p, level, flag, high, note_html=""):
    """p: probability or None (empty dial). level: Low / Medium / High or None."""
    cx, cy, r = 150, 146, 118
    bands = [("Low", 0, flag), ("Medium", flag, high), ("High", high, 1)]
    arcs = "".join(
        f'<path d="{_arc(cx, cy, r, a, b)}" stroke="{LEVEL_COLOR[n]}" '
        f'stroke-opacity="{1 if n == level else (0.22 if level else 0.35)}" />'
        for n, a, b in bands)
    ticks = ""
    for v in [0, 0.1, 0.25, 0.5, 1]:
        x, y = _pt(cx, cy, r + 20, v)
        anchor = "end" if v < 0.2 else ("start" if v > 0.6 else "middle")
        ticks += (f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}">'
                  f'{round(v * 100)}%</text>')
    if p is None:
        needle, number, head, body = "", "—", "Waiting for an animal", (
            "Fill in the kennel card and press <b>Score this animal</b>.")
        num_css = ""
    else:
        angle = -90 + 180 * math.sqrt(max(0.0, min(1.0, p)))
        needle = (f'<g class="lsr-needle" style="--to:{angle:.1f}deg">'
                  f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - r + 16}" />'
                  f'<circle cx="{cx}" cy="{cy}" r="7" /></g>')
        shown = max(1, round(p * 100))
        number = '<span class="lsr-count"></span>'
        num_css = (f".lsr-count{{--n:{shown};animation:lsr-count 1.1s cubic-bezier(.2,.8,.2,1) "
                   f"both;counter-reset:n var(--n)}}.lsr-count::after{{content:counter(n) '%'}}")
        if p < 0.01:
            number = "&lt;1%"
        head = LEVEL_HEADLINE[level]
        body = {
            "High": "About half of past animals that scored this high stayed over 30 days. "
                    "A good candidate for a foster home or a promotion slot this week.",
            "Medium": "Above the cut-off that best separates long stays from short ones. "
                      "Check in again if the animal is still here next week.",
            "Low": "Most past animals that scored this low left within 30 days.",
        }[level]
    chips = "".join(
        f'<span class="lsr-chip{" on" if n == level else ""}" style="--c:{LEVEL_COLOR[n]}">{n}</span>'
        for n in ["Low", "Medium", "High"])
    return f"""
<style>
@property --n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}
@keyframes lsr-count {{ from {{ --n: 0; }} }}
@keyframes lsr-swing {{ from {{ transform: rotate(-90deg); }} to {{ transform: rotate(var(--to)); }} }}
{num_css}
.lsr-dial {{ display: flex; gap: 28px; align-items: center; flex-wrap: wrap; }}
.lsr-dial > div {{ flex: 1 1 260px; min-width: 0; }}
.lsr-dial svg {{ width: 300px; max-width: 100%; height: auto; overflow: visible; flex: 0 0 auto; }}
.lsr-dial path {{ fill: none; stroke-width: 22; stroke-linecap: butt; }}
.lsr-dial text {{ font-size: 12px; fill: #5d6b72; font-family: 'Atkinson Hyperlegible', sans-serif; }}
.lsr-needle {{ transform-origin: {cx}px {cy}px; transform: rotate(var(--to));
  animation: lsr-swing 1.1s cubic-bezier(.2,.8,.2,1) both; }}
.lsr-needle line {{ stroke: #22313a; stroke-width: 4; stroke-linecap: round; }}
.lsr-needle circle {{ fill: #22313a; }}
.lsr-dial .num {{ font-family: 'Young Serif', serif; font-size: 64px; line-height: 1; color: #22313a;
  font-variant-numeric: tabular-nums; }}
.lsr-dial .num-sub {{ color: #5d6b72; font-size: 14px; margin: 4px 0 14px; }}
.lsr-dial .head {{ font-family: 'Young Serif', serif; font-size: 24px; line-height: 1.2; margin-bottom: 6px; }}
.lsr-dial .body {{ font-size: 15.5px; line-height: 1.5; color: #22313a; max-width: 46ch; }}
.lsr-dial .note {{ font-size: 13.5px; line-height: 1.5; color: #5d6b72; max-width: 50ch; margin-top: 10px; }}
.lsr-chips {{ display: flex; gap: 6px; margin-bottom: 12px; }}
.lsr-chip {{ font-size: 13px; font-weight: 700; padding: 3px 11px; border-radius: 999px;
  color: #5d6b72; background: #eef1ea; }}
.lsr-chip.on {{ color: #fff; background: var(--c); }}
@media (prefers-reduced-motion: reduce) {{ .lsr-needle, .lsr-count {{ animation: none; }} }}
</style>
<div class="lsr-dial" role="img" aria-label="Long-stay risk dial">
  <svg viewBox="0 0 300 160">{arcs}{ticks}{needle}</svg>
  <div>
    <div class="num">{number}</div>
    <div class="num-sub">chance of staying longer than 30 days</div>
    <div class="lsr-chips">{chips}</div>
    <div class="head">{head}</div>
    <div class="body">{body}</div>
    {note_html}
  </div>
</div>"""


# ----------------------------------------------------------------------
def kennel_cards_html(cards):
    """cards: dicts with rank, id, species, age, breed, intake, risk (0-1), level, why."""
    items = []
    for i, c in enumerate(cards):
        why = "".join(f"<li>{html.escape(w)}</li>" for w in c["why"]) or \
            "<li>No single input stands out; the mix of traits adds up.</li>"
        items.append(f"""
<article class="lsr-kc" style="--c:{LEVEL_COLOR[c['level']]};--d:{i * 70}ms">
  <div class="top"><span class="rank">{c['rank']}</span>
    <span class="lvl">{LEVEL_HEADLINE[c['level']]}</span></div>
  <div class="id">{html.escape(str(c['id']))}</div>
  <div class="who">{html.escape(c['species'])}, {html.escape(c['age'])}</div>
  <div class="breed">{html.escape(c['breed'])}</div>
  <div class="risk"><span>{c['risk'] * 100:.0f}%</span> chance of a stay over 30 days</div>
  <div class="bar"><i style="width:{max(2, c['risk'] * 100):.0f}%"></i></div>
  <ul>{why}</ul>
  <div class="intake">{html.escape(c['intake'])}</div>
</article>""")
    return f"""
<style>
@keyframes lsr-deal {{ from {{ opacity: 0; transform: translateY(-26px) rotate(-4deg); }}
  to {{ opacity: 1; transform: none; }} }}
.lsr-wall {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(218px, 1fr)); gap: 18px;
  margin: 4px 0 8px; }}
.lsr-kc {{ position: relative; background: #fff; border: 1px solid #dfe4dc; border-radius: 12px;
  padding: 30px 16px 14px; box-shadow: 0 14px 26px -22px rgba(34,49,58,.55);
  border-top: 7px solid var(--c); animation: lsr-deal .55s cubic-bezier(.2,.8,.2,1) var(--d) both;
  font-family: 'Atkinson Hyperlegible', sans-serif; color: #22313a; }}
.lsr-kc::before {{ content: ""; position: absolute; top: 9px; left: 50%; width: 14px; height: 14px;
  margin-left: -7px; border-radius: 50%; background: #fbfcf9; box-shadow: inset 0 1px 2px rgba(34,49,58,.4); }}
.lsr-kc .top {{ position: absolute; top: 6px; left: 12px; right: 12px; display: flex;
  justify-content: space-between; align-items: baseline; }}
.lsr-kc .rank {{ font-family: 'Young Serif', serif; font-size: 22px; }}
.lsr-kc .lvl {{ font-size: 12px; font-weight: 700; color: var(--c); }}
.lsr-kc .id {{ font-family: 'Young Serif', serif; font-size: 20px; margin-top: 8px; }}
.lsr-kc .who {{ font-size: 14px; }}
.lsr-kc .breed {{ font-size: 14px; color: #5d6b72; min-height: 1.4em; }}
.lsr-kc .risk {{ font-size: 13px; color: #5d6b72; margin-top: 10px; }}
.lsr-kc .risk span {{ font-family: 'Young Serif', serif; font-size: 30px; color: #22313a; margin-right: 4px; }}
.lsr-kc .bar {{ height: 6px; border-radius: 3px; background: #eef1ea; margin: 6px 0 10px; overflow: hidden; }}
.lsr-kc .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 3px; }}
.lsr-kc ul {{ margin: 0; padding-left: 18px; font-size: 13.5px; line-height: 1.45; }}
.lsr-kc .intake {{ font-size: 12.5px; color: #5d6b72; margin-top: 10px; border-top: 1px dashed #dfe4dc;
  padding-top: 8px; }}
@media (prefers-reduced-motion: reduce) {{ .lsr-kc {{ animation: none; }} }}
</style>
<div class="lsr-wall">{''.join(items)}</div>"""
