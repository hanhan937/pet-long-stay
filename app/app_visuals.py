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
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
COMPONENTS = APP_DIR / "components"
STATIC = APP_DIR / "static"
ART = APP_DIR / "art"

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
# Fixed drawings (app/art/*.svg).
def _art(name):
    """An SVG file from app/art/ without its comments, ready to put in the page."""
    svg = (ART / name).read_text(encoding="utf-8")
    return re.sub(r"<!--.*?-->", "", svg, flags=re.S).strip()


LOGO_SVG = _art("logo.svg")

# Risk dial: a thick arc on a square-root scale (the same scale as the animal field, so
# low scores stay readable), the percentage in the middle, the level cut-offs as ticks.
def _pt(cx, cy, r, v):
    a = math.pi * (1 - math.sqrt(max(0.0, min(1.0, v))))
    return cx + r * math.cos(a), cy - r * math.sin(a)


def dial_html(p, level, flag, high, note_html=""):
    """p: probability or None (empty dial). level: Low / Medium / High or None."""
    cx, cy, r = 160, 168, 128
    track = f"M{cx - r},{cy} A{r},{r} 0 0 1 {cx + r},{cy}"
    ticks = ""
    # The two cut-offs sit close together, so their labels point away from each other.
    for v, name, anchor, dx in [(flag, "Medium", "end", -4), (high, "High", "start", 4)]:
        x0, y0 = _pt(cx, cy, r - 15, v)
        x1, y1 = _pt(cx, cy, r + 19, v)
        ticks += (f'<line class="tick" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}"/>'
                  f'<text class="cut" x="{x1 + dx:.1f}" y="{y1 - 4:.1f}" text-anchor="{anchor}">'
                  f'{name} from {v * 100:.0f}%</text>')
    ends = (f'<text class="end" x="{cx - r}" y="{cy + 22}" text-anchor="middle">0%</text>'
            f'<text class="end" x="{cx + r}" y="{cy + 22}" text-anchor="middle">100%</text>')
    color = LEVEL_COLOR.get(level, "#c9d1c7")
    if p is None:
        fill = knob = ""
        number = '<span class="dash">—</span>'
        head, body = "Waiting for an animal", (
            "Fill in the kennel card and press <b>Score this animal</b>.")
        anim_css = ""
    else:
        pos = math.sqrt(max(0.0, min(1.0, p))) * 100
        fill = (f'<path class="fill" d="{track}" pathLength="100" stroke="{color}" '
                f'style="--off:{100 - pos:.2f}"/>')
        knob = (f'<g class="knob" style="--to:{pos * 1.8:.1f}deg">'
                f'<circle cx="{cx - r}" cy="{cy}" r="15" fill="#fff" stroke="{color}" stroke-width="5"/></g>')
        shown = max(1, round(p * 100))
        number = '<span class="count"></span>' if p >= 0.01 else "&lt;1%"
        anim_css = (f".lsr-dial .count{{--n:{shown};animation:lsr-count 1.2s cubic-bezier(.2,.8,.2,1) both;"
                    f"counter-reset:n var(--n)}}.lsr-dial .count::after{{content:counter(n) '%'}}")
        head = LEVEL_HEADLINE[level]
        body = {
            "High": "About half of past animals that scored this high stayed over 30 days. "
                    "A good candidate for a foster home or a promotion slot this week.",
            "Medium": "Above the cut-off that best separates long stays from short ones. "
                      "Check in again if the animal is still here next week.",
            "Low": "Most past animals that scored this low left within 30 days.",
        }[level]
    chips = "".join(
        f'<span class="chip{" on" if n == level else ""}" style="--c:{LEVEL_COLOR[n]}">'
        f'<i></i>{n}</span>' for n in ["Low", "Medium", "High"])
    # The number is HTML (a counter in ::after), so it sits over the SVG, not inside it.
    return f"""
<style>
@property --n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}
@keyframes lsr-count {{ from {{ --n: 0; }} }}
@keyframes lsr-fill {{ from {{ stroke-dashoffset: 100; }} }}
@keyframes lsr-knob {{ from {{ transform: rotate(0deg); }} }}
{anim_css}
.lsr-dial {{ display: flex; gap: 32px; align-items: center; flex-wrap: wrap; font-family: 'Plus Jakarta Sans', sans-serif; }}
.lsr-dial .gauge {{ position: relative; width: 320px; max-width: 100%; flex: 0 0 auto; }}
.lsr-dial svg {{ width: 100%; height: auto; overflow: visible; display: block; }}
.lsr-dial .track {{ fill: none; stroke: #eef1ea; stroke-width: 26; stroke-linecap: round; }}
.lsr-dial .fill {{ fill: none; stroke-width: 26; stroke-linecap: round; stroke-dasharray: 100;
  stroke-dashoffset: var(--off); animation: lsr-fill 1.2s cubic-bezier(.2,.8,.2,1) both; }}
.lsr-dial .knob {{ transform-origin: {cx}px {cy}px; transform: rotate(var(--to));
  animation: lsr-knob 1.2s cubic-bezier(.2,.8,.2,1) both; filter: drop-shadow(0 3px 4px rgba(31,45,53,.25)); }}
.lsr-dial .tick {{ stroke: #1f2d35; stroke-width: 2; opacity: .35; }}
.lsr-dial .cut {{ font-size: 11.5px; font-weight: 600; fill: #5b6970; }}
.lsr-dial .end {{ font-size: 11.5px; fill: #8a969b; }}
.lsr-dial .center {{ position: absolute; left: 0; right: 0; top: 52%; text-align: center; }}
.lsr-dial .num {{ font-size: 54px; font-weight: 800; letter-spacing: -0.04em; line-height: 1; color: #1f2d35;
  font-variant-numeric: tabular-nums; }}
.lsr-dial .num .dash {{ color: #c9d1c7; }}
.lsr-dial .num-sub {{ font-size: 12.5px; color: #5b6970; margin-top: 4px; }}
.lsr-dial .text {{ flex: 1 1 260px; min-width: 0; }}
.lsr-dial .chips {{ display: flex; gap: 6px; margin-bottom: 12px; }}
.lsr-dial .chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 700;
  padding: 4px 11px; border-radius: 999px; color: #8a969b; background: #f2f4ef; }}
.lsr-dial .chip i {{ width: 7px; height: 7px; border-radius: 50%; background: currentColor; opacity: .6; }}
.lsr-dial .chip.on {{ color: #fff; background: var(--c); box-shadow: 0 6px 14px -8px var(--c); }}
.lsr-dial .chip.on i {{ background: #fff; opacity: 1; }}
.lsr-dial .head {{ font-size: 23px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; margin-bottom: 6px; color: #1f2d35; }}
.lsr-dial .body {{ font-size: 15px; line-height: 1.55; color: #1f2d35; max-width: 48ch; }}
.lsr-dial .note {{ font-size: 13px; line-height: 1.5; color: #5b6970; max-width: 52ch; margin-top: 10px;
  padding-left: 12px; border-left: 2px solid #e1e6df; }}
@media (prefers-reduced-motion: reduce) {{ .lsr-dial .fill, .lsr-dial .knob, .lsr-dial .count {{ animation: none; }} }}
</style>
<div class="lsr-dial" role="img" aria-label="Long-stay risk dial">
  <div class="gauge">
    <svg viewBox="-10 0 340 200"><path class="track" d="{track}"/>{fill}{ticks}{ends}{knob}</svg>
    <div class="center"><div class="num">{number}</div>
      <div class="num-sub">chance of a stay over 30 days</div></div>
  </div>
  <div class="text">
    <div class="chips">{chips}</div>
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
        rows = []
        for w in c["why"]:                       # "Breed: Pit Bull Mix (+23 pts)"
            text, _, pts = w.rpartition(" (+")
            name, _, value = text.partition(": ")
            rows.append(f'<li><span><b>{html.escape(name)}</b> {html.escape(value)}</span>'
                        f'<em>+{html.escape(pts.replace(" pts)", ""))}</em></li>')
        why = "".join(rows) or "<li><span>No single input stands out; the mix of traits adds up.</span></li>"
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
.lsr-kc {{ position: relative; background: #fff; border: 1px solid #dfe4dc; border-radius: 18px;
  padding: 34px 16px 14px; box-shadow: 0 1px 2px rgba(31,45,53,.05), 0 16px 32px -20px rgba(31,45,53,.35);
  border-top: 7px solid var(--c); animation: lsr-deal .55s cubic-bezier(.2,.8,.2,1) var(--d) both;
  font-family: 'Plus Jakarta Sans', sans-serif; color: #22313a; }}
.lsr-kc::before {{ content: ""; position: absolute; top: 9px; left: 50%; width: 14px; height: 14px;
  margin-left: -7px; border-radius: 50%; background: #f2f4ef; box-shadow: inset 0 1px 2px rgba(31,45,53,.4); }}
.lsr-kc .top {{ position: absolute; top: 12px; left: 14px; right: 14px; display: flex;
  justify-content: space-between; align-items: baseline; }}
.lsr-kc .rank {{ width: 26px; height: 26px; border-radius: 50%; background: var(--c); color: #fff; font-size: 13px;
  font-weight: 800; display: grid; place-items: center; }}
.lsr-kc .lvl {{ font-size: 12px; font-weight: 700; color: var(--c); }}
.lsr-kc .id {{ font-size: 19px; font-weight: 800; letter-spacing: -0.02em; margin-top: 10px; }}
.lsr-kc .who {{ font-size: 14px; }}
.lsr-kc .breed {{ font-size: 14px; color: #5d6b72; min-height: 1.4em; }}
.lsr-kc .risk {{ font-size: 13px; color: #5d6b72; margin-top: 10px; }}
.lsr-kc .risk span {{ font-size: 30px; font-weight: 800; letter-spacing: -0.04em; color: #1f2d35; margin-right: 4px; }}
.lsr-kc .bar {{ height: 6px; border-radius: 3px; background: #eef1ea; margin: 6px 0 10px; overflow: hidden; }}
.lsr-kc .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 3px; }}
.lsr-kc ul {{ list-style: none; margin: 0; padding: 0; font-size: 13px; line-height: 1.4; }}
.lsr-kc li {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; padding: 5px 0;
  border-top: 1px solid #f0f2ee; }}
.lsr-kc li:first-child {{ border-top: none; }}
.lsr-kc li b {{ font-weight: 700; display: block; color: #1f2d35; }}
.lsr-kc li span {{ color: #5b6970; }}
.lsr-kc li em {{ font-style: normal; font-weight: 800; font-size: 12px; color: #b8352f; background: #fbeceb;
  padding: 2px 7px; border-radius: 999px; white-space: nowrap; }}
.lsr-kc .intake {{ font-size: 12.5px; color: #5d6b72; margin-top: 10px; border-top: 1px dashed #dfe4dc;
  padding-top: 8px; }}
@media (prefers-reduced-motion: reduce) {{ .lsr-kc {{ animation: none; }} }}
</style>
<div class="lsr-wall">{''.join(items)}</div>"""
