"""Animated and styled pieces of the app (used by app/app.py).

- component(): an HTML template from app/components/ with its data filled in, shown in
  an iframe. herd.html (three.js) draws every past animal; river.html (d3) draws 12
  years of intakes. Their data files are in app/static/ (src/build_app_visuals.py).
- dial_html(): the risk dial (SVG + CSS animation, no script).
- kennel_cards_html(): the Weekly list's top animals as name-tag cards.
- avatar_svg(): a small drawn cat or dog (adult or baby) in roughly the animal's colours,
  for the Weekly list cards (and the kennel card when 3D is not available).
- buddy.html (three.js): the cartoon cat or dog on the kennel card. buddy_payload() turns
  the form into its look (species, coat, age) and mood (risk level).
- playroom.html (three.js): decoration only, pet toys floating next to each page title.
- empty_state_html(): the Predict screen before anything is scored. LOGO_SVG: the header
  logo. Both are fixed drawings in app/art/.
All drawings are plain SVG made for this app (no image files from elsewhere). Their CSS,
animations included, is in app/theme.css; the numbers that depend on the data (the
long-stay limit in days, the age groups) are passed in by app.py from app_metadata.json.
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

LEVELS = ["Low", "Medium", "High"]
LEVEL_COLOR = {"Low": "#3fae7f", "Medium": "#f2a541", "High": "#ef6461"}  # = config.toml
# A flag sends extra help (promotion, foster), so the levels are worded as help, not as a
# judgement of the animal (see docs/model_results.md, "Groups").
LEVEL_HEADLINE = {"High": "Needs extra help now", "Medium": "Worth watching",
                  "Low": "Likely to move on"}
NAMED_HEADLINE = {"High": "{name} needs extra help now", "Medium": "{name} is worth watching",
                  "Low": "{name} will likely move on soon"}
TILT = (-1.2, 0.8, -0.4, 1.1)      # Weekly cards hang a little crooked, like real name tags
LEVEL_BODY = {   # {days}: the long-stay limit
    "High": "About half of past animals that scored this high stayed over {days} days. "
            "A good candidate for a foster home or a promotion slot this week.",
    "Medium": "Above the cut-off that best separates long stays from short ones. "
              "Check in again if the animal is still here next week.",
    "Low": "Most past animals that scored this low left within {days} days.",
}


def _template(name):   # small files; read each time so edits show up
    return (COMPONENTS / name).read_text(encoding="utf-8")


def component(name, payload, height, pad=40):
    """pad: extra frame height below the drawing (legends, tooltips); 0 when not needed."""
    page = (_template(name).replace("__PAYLOAD__", json.dumps(payload))
            .replace("__HEIGHT__", str(int(height))))
    components.html(page, height=height + pad, scrolling=False)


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

# One paw print in a 24 x 24 box: the dial's knob (and, URL-encoded, the busy bar's trail
# in app/theme.css).
PAW_PATH = ('<ellipse cx="7" cy="9" rx="2.4" ry="3.1"/><ellipse cx="12" cy="6.2" rx="2.4" ry="3.2"/>'
            '<ellipse cx="17" cy="9" rx="2.4" ry="3.1"/><ellipse cx="20" cy="14" rx="2" ry="2.6"/>'
            '<path d="M12 12c-3.6 0-6.8 4.6-6.8 7.2 0 2.1 1.9 2.9 3.4 2.4 1.3-.4 2.1-1 3.4-1s2.1.6 '
            '3.4 1c1.5.5 3.4-.3 3.4-2.4 0-2.6-3.2-7.2-6.8-7.2z"/>')


# ----------------------------------------------------------------------
# Drawn animals (avatar_svg). Shapes are in a 120 x 120 box; the colours are named here.
PAINT = {
    "ink": "#2b2d38",            # eyes, nose, mouth
    "eye_ring": "#f6f1e8",       # light ring so eyes show on dark fur
    "blush": "#f4a3a3", "nose": "#f08f8f", "inner_ear": "#f4b6b6",
    "muzzle": "#f7efe3", "muzzle_on_white": "#fffaf2",
    "whisker": "#8a8378", "whisker_on_dark": "#cfc8bd",
    "patch_orange": "#e8a05a", "patch_black": "#3d3735", "patch_brown": "#9a6a43",
    "collar": "#4b5cc4", "bell": "#f2c14e", "bell_edge": "#c99a2a",
}
AVATAR_BG = {"Cat": "#eaf0f6", "Dog": "#fdeee4"}
# First colour word of the shelter's colour text -> fur colour. Anything unknown is tan.
FUR = {"black": "#3d3735", "white": "#f6f1e8", "brown": "#9a6a43", "chocolate": "#7a5236",
       "liver": "#7a5236", "sable": "#8a6a4a", "brindle": "#8a6a4a", "tan": "#d9b07c",
       "fawn": "#d9b07c", "buff": "#e6c89a", "cream": "#efdcbc", "yellow": "#e6c27a",
       "gold": "#e0b060", "apricot": "#e8b48a", "orange": "#e8a05a", "red": "#d98a4e",
       "ruddy": "#c97b48", "gray": "#9aa3ad", "grey": "#9aa3ad", "blue": "#8f9bab",
       "silver": "#c0c6cc", "lilac": "#bdb3c4", "seal": "#5a4636", "lynx": "#8f8a84",
       "flame": "#e08a4a"}
DEFAULT_FUR = FUR["tan"]
HEARTS = [(60, 30, ""), (80, 36, " h2"), (40, 36, " h3"), (94, 48, " h4"), (26, 48, " h5")]


def _darken(hex_color, k=0.72):
    return "#" + "".join(f"{round(int(hex_color[i:i + 2], 16) * k):02x}" for i in (1, 3, 5))


def _is_dark(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b < 90


def _fur(color):
    """Shelter colour text ('Brown Tabby/White', 'Calico', 'Seal Point') -> what to draw."""
    parts = [p.strip().lower() for p in str(color or "").split("/")]
    first = parts[0].split() if parts and parts[0] else []
    words = set(" ".join(parts).split())
    pattern = None
    if "tabby" in words:
        pattern = "tabby"
    if words & {"calico", "tortie", "torbie", "tricolor"}:
        pattern = "patches"
    if "point" in words:
        pattern = "point"
    main = next((FUR[w] for w in first if w in FUR), None)
    point = None
    if pattern == "point":                       # light body, darker ears and mask
        point, main = main or FUR["seal"], FUR["cream"]
    elif "tortie" in words:
        main = FUR["black"]
    elif main is None:
        main = FUR["white"] if pattern == "patches" else DEFAULT_FUR
    patch = None
    if len(parts) > 1 and parts[1]:
        patch = next((FUR[w] for w in parts[1].split() if w in FUR), FUR["white"])
    return main, patch, pattern, point


def avatar_svg(animal_type, baby=False, color="", animate=False, nonce=0, hearts=False):
    """A drawn cat or dog head. baby: kitten / puppy proportions. animate: blink, wiggle
    and little hearts now (nonce changes the markup so they replay on every Score).
    hearts: include the hearts anyway, for a drawing that plays them when clicked."""
    P = PAINT
    main, patch, pattern, point = _fur(color)
    dark = _darken(main)
    light = patch or (P["muzzle_on_white"] if main == FUR["white"] else P["muzzle"])
    eye_r, eye_y, eye_dx = (6.2, 66, 15) if baby else (4.6, 62, 16)

    def eye(cx):
        ring = (f'<circle cx="{cx}" cy="{eye_y}" r="{eye_r + 1.8}" fill="{P["eye_ring"]}"/>'
                if _is_dark(main) or (point and _is_dark(point)) else "")
        return (f'<g class="lsr-eye">{ring}<circle cx="{cx}" cy="{eye_y}" r="{eye_r}" fill="{P["ink"]}"/>'
                f'<circle cx="{cx + eye_r * .35:.1f}" cy="{eye_y - eye_r * .4:.1f}" r="{eye_r * .35:.1f}" '
                'fill="#fff"/></g>')

    eyes = eye(60 - eye_dx) + eye(60 + eye_dx)
    cheeks = "".join(f'<ellipse cx="{x}" cy="{eye_y + 13}" rx="6" ry="3.5" fill="{P["blush"]}" '
                     'opacity=".55"/>' for x in (33, 87))
    s = []
    if animal_type == "Cat":
        ear, rx, ry = (16, 40, 36) if baby else (22, 38, 32)
        ear_fill = point or main
        s.append(f'<path d="M26 52 L30 {52 - ear - 10} L50 40 Z" fill="{ear_fill}"/>'
                 f'<path d="M94 52 L90 {52 - ear - 10} L70 40 Z" fill="{ear_fill}"/>'
                 f'<path d="M31 48 L33 {52 - ear - 2} L45 42 Z" fill="{P["inner_ear"]}"/>'
                 f'<path d="M89 48 L87 {52 - ear - 2} L75 42 Z" fill="{P["inner_ear"]}"/>'
                 f'<ellipse cx="60" cy="68" rx="{rx}" ry="{ry}" fill="{main}"/>')
        if pattern == "tabby":
            s.append(f'<path d="M48 40 q2 8 0 14 M60 37 v15 M72 40 q-2 8 0 14 M24 64 h10 M86 64 h10 '
                     f'M25 72 h9 M86 72 h9" stroke="{dark}" stroke-width="3" fill="none" '
                     'stroke-linecap="round"/>')
        elif pattern == "patches":
            s.append(f'<path d="M30 52 q10 -14 26 -12 q-4 14 -22 22 z" fill="{P["patch_orange"]}"/>'
                     f'<path d="M70 42 q16 0 20 16 q-14 0 -20 -16z" fill="{P["patch_black"]}"/>')
        if point:
            s.append(f'<ellipse cx="60" cy="{eye_y + 12}" rx="17" ry="13" fill="{point}" opacity=".85"/>')
        if patch:
            s.append(f'<ellipse cx="60" cy="82" rx="18" ry="13" fill="{light}"/>')
        whisker = P["whisker_on_dark"] if _is_dark(main) else P["whisker"]
        s.append(eyes + cheeks +
                 f'<path d="M57 {eye_y + 9} h6 l-3 3.5 z" fill="{P["nose"]}"/>'
                 f'<path d="M60 {eye_y + 12.5} q-3 5 -7 3 M60 {eye_y + 12.5} q3 5 7 3" '
                 f'stroke="{P["ink"]}" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
                 f'<path d="M28 {eye_y + 8} l-16 -3 M28 {eye_y + 12} l-16 2 M92 {eye_y + 8} l16 -3 '
                 f'M92 {eye_y + 12} l16 2" stroke="{whisker}" stroke-width="1.3" stroke-linecap="round"/>')
    else:
        rx, ry = (38, 35) if baby else (35, 34)
        ear_y, ear_ry = (66, 20) if baby else (60, 24)
        s.append(f'<ellipse cx="22" cy="{ear_y}" rx="11" ry="{ear_ry}" fill="{dark}" '
                 f'transform="rotate(16 22 {ear_y})"/>'
                 f'<ellipse cx="98" cy="{ear_y}" rx="11" ry="{ear_ry}" fill="{dark}" '
                 f'transform="rotate(-16 98 {ear_y})"/>'
                 f'<ellipse cx="60" cy="66" rx="{rx}" ry="{ry}" fill="{main}"/>')
        if pattern == "patches":
            s.append(f'<path d="M30 50 q6 -18 26 -18 q-2 16 -20 26 z" fill="{P["patch_black"]}"/>'
                     f'<ellipse cx="80" cy="74" rx="8" ry="6" fill="{P["patch_brown"]}"/>')
        if patch:
            s.append(f'<path d="M60 40 q-8 14 -18 40 q18 18 36 0 q-10 -26 -18 -40z" fill="{light}"/>')
        s.append(f'<ellipse cx="60" cy="{eye_y + 17}" rx="17" ry="12" fill="{light}"/>' + eyes + cheeks +
                 f'<ellipse cx="60" cy="{eye_y + 11}" rx="6" ry="4.2" fill="{P["ink"]}"/>'
                 f'<path d="M60 {eye_y + 15} v4 M60 {eye_y + 19} q-5 4 -9 1 M60 {eye_y + 19} q5 4 9 1" '
                 f'stroke="{P["ink"]}" stroke-width="1.7" fill="none" stroke-linecap="round"/>'
                 f'<path d="M56 {eye_y + 22} q4 8 8 0 z" fill="{P["nose"]}"/>')
    s.append(f'<path d="M30 96 q30 12 60 0" stroke="{P["collar"]}" stroke-width="6" fill="none" '
             f'stroke-linecap="round"/><circle cx="60" cy="104" r="4.5" fill="{P["bell"]}" '
             f'stroke="{P["bell_edge"]}" stroke-width="1.2"/>')
    cls = "lsr-avatar scored" if animate else "lsr-avatar"
    heart_marks = "".join(f'<text class="lsr-heart{c}" x="{x}" y="{y}">&#9829;</text>'
                          for x, y, c in HEARTS) if animate or hearts else ""
    return (f'<svg class="{cls}" data-n="{nonce}" viewBox="0 0 120 120" aria-hidden="true">'
            f'<g class="lsr-head">{"".join(s)}</g>{heart_marks}</svg>')


def life_stage(animal_type, age_days, age_bins):
    """'Kitten' / 'Puppy' in the data's two younger age groups (up to 1 year), 'Senior' in
    the oldest one. age_bins: the group edges in days, meta["age"]["group_bins_days"]
    (last edge None = no upper limit)."""
    if age_days is None or age_days != age_days:          # unknown age
        return None
    if age_days <= age_bins[2]:
        return "Kitten" if animal_type == "Cat" else "Puppy"
    if age_days > age_bins[3]:
        return f"Senior {animal_type.lower()}"
    return f"Adult {animal_type.lower()}"


def _is_baby(stage):
    return stage in ("Kitten", "Puppy")


# ----------------------------------------------------------------------
# The 3D buddy (app/components/buddy.html): its look comes from the same colour parsing
# as the drawings, its mood from the risk level. The drawing is sent along as a fallback
# for browsers without WebGL or without access to the three.js CDN.
def _buddy_coat(color):
    main, patch, pattern, point = _fur(color)
    if pattern == "point":
        return {"base": main, "patch": point, "pattern": "point"}
    if pattern == "patches":
        light = main in (FUR["white"], FUR["cream"])
        return {"base": main, "patch": PAINT["patch_orange"], "pattern": "calico" if light else "patched"}
    return {"base": main, "patch": patch, "pattern": pattern or ("patched" if patch else "solid")}


def pet_svg(animal_type, baby, color, mood="idle"):
    """The flat drawing with a mood, the same four as the 3D pet: idle, calm (Medium),
    happy (Low), sad (High). Used where the 3D pet cannot run (no WebGL, no internet for
    three.js). Animation classes (head tilt / hop / slump, sign, hearts) are styled in
    app/components/buddy.html."""
    P = PAINT
    main, patch, pattern, point = _fur(color)
    dark = _darken(main)
    light = patch or (P["muzzle_on_white"] if main == FUR["white"] else P["muzzle"])
    eye_r, eye_y, eye_dx = (6.2, 66, 15) if baby else (4.6, 62, 16)
    ink = P["ink"]
    ring_needed = _is_dark(main) or (point and _is_dark(point))

    def eye(cx):
        if mood == "happy":                       # closed, smiling eyes  ^ ^
            return (f'<path d="M{cx - eye_r - 1} {eye_y + 1} q{eye_r + 1} {-eye_r * 1.7} {2 * eye_r + 2} 0" '
                    f'stroke="{P["eye_ring"] if ring_needed else ink}" stroke-width="{3.2 if ring_needed else 2.6}" '
                    f'fill="none" stroke-linecap="round"/>')
        r = eye_r * (0.9 if mood == "sad" else 1)
        dy = 1.2 if mood == "sad" else 0           # worried: looking a little down
        ring = (f'<circle cx="{cx}" cy="{eye_y}" r="{eye_r + 1.8}" fill="{P["eye_ring"]}"/>' if ring_needed else "")
        return (f'<g class="eye">{ring}<circle cx="{cx}" cy="{eye_y + dy}" r="{r}" fill="{ink}"/>'
                f'<circle cx="{cx + r * .35:.1f}" cy="{eye_y + dy - r * .4:.1f}" r="{r * .38:.1f}" fill="#fff"/></g>')

    def brows():
        y = eye_y - eye_r - 5
        col = P["eye_ring"] if ring_needed else ink
        if mood == "sad":       # inner ends up: worried
            d = f"M{60 - eye_dx - 6} {y + 1} L{60 - eye_dx + 5} {y - 3} M{60 + eye_dx - 5} {y - 3} L{60 + eye_dx + 6} {y + 1}"
        elif mood == "calm":    # one brow up: "hmm?"
            d = f"M{60 - eye_dx - 6} {y} L{60 - eye_dx + 5} {y} M{60 + eye_dx - 5} {y - 4} L{60 + eye_dx + 6} {y - 6}"
        else:
            return ""
        return f'<path d="{d}" stroke="{col}" stroke-width="2.4" stroke-linecap="round" fill="none"/>'

    blush_op = {"happy": .85, "sad": .3}.get(mood, .55)
    cheeks = "".join(f'<ellipse cx="{x}" cy="{eye_y + 13}" rx="6" ry="3.5" fill="{P["blush"]}" '
                     f'opacity="{blush_op}"/>' for x in (33, 87))

    def mouth(y0):
        if mood == "happy":     # open, with tongue
            return (f'<path d="M51 {y0} q9 12 18 0 z" fill="{ink}"/>'
                    f'<path d="M55 {y0 + 4.5} q5 6 10 0 q-5 -2.5 -10 0z" fill="{P["nose"]}"/>')
        if mood == "sad":
            return (f'<path d="M53 {y0 + 4} q7 -6 14 0" stroke="{ink}" stroke-width="1.8" fill="none" '
                    'stroke-linecap="round"/>')
        if mood == "calm":
            return (f'<path d="M55 {y0 + 1.5} q5 1.5 10 -1" stroke="{ink}" stroke-width="1.8" fill="none" '
                    'stroke-linecap="round"/>')
        return (f'<path d="M60 {y0} q-4 4.5 -8 2 M60 {y0} q4 4.5 8 2" stroke="{ink}" stroke-width="1.7" '
                'fill="none" stroke-linecap="round"/>')

    s = []
    if animal_type == "Cat":
        ear, rx, ry = (16, 40, 36) if baby else (22, 38, 32)
        ear_fill = point or main
        tilt = {"sad": 14, "happy": -4}.get(mood, 0)      # ears flatten when worried
        s.append(f'<g transform="rotate({-tilt} 38 46)"><path d="M26 52 L30 {52 - ear - 10} L50 40 Z" fill="{ear_fill}"/>'
                 f'<path d="M31 48 L33 {52 - ear - 2} L45 42 Z" fill="{P["inner_ear"]}"/></g>'
                 f'<g transform="rotate({tilt} 82 46)"><path d="M94 52 L90 {52 - ear - 10} L70 40 Z" fill="{ear_fill}"/>'
                 f'<path d="M89 48 L87 {52 - ear - 2} L75 42 Z" fill="{P["inner_ear"]}"/></g>'
                 f'<ellipse cx="60" cy="68" rx="{rx}" ry="{ry}" fill="{main}"/>')
        if pattern == "tabby":
            s.append(f'<path d="M48 40 q2 8 0 14 M60 37 v15 M72 40 q-2 8 0 14 M24 64 h10 M86 64 h10 '
                     f'M25 72 h9 M86 72 h9" stroke="{dark}" stroke-width="3" fill="none" stroke-linecap="round"/>')
        elif pattern == "patches":
            s.append(f'<path d="M30 52 q10 -14 26 -12 q-4 14 -22 22 z" fill="{P["patch_orange"]}"/>'
                     f'<path d="M70 42 q16 0 20 16 q-14 0 -20 -16z" fill="{P["patch_black"]}"/>')
        if point:
            s.append(f'<ellipse cx="60" cy="{eye_y + 12}" rx="17" ry="13" fill="{point}" opacity=".85"/>')
        if patch:
            s.append(f'<ellipse cx="60" cy="82" rx="18" ry="13" fill="{light}"/>')
        whisker = P["whisker_on_dark"] if _is_dark(main) else P["whisker"]
        s.append(eye(60 - eye_dx) + eye(60 + eye_dx) + brows() + cheeks +
                 f'<path d="M57 {eye_y + 9} h6 l-3 3.5 z" fill="{P["nose"]}"/>' + mouth(eye_y + 12.5) +
                 f'<path d="M28 {eye_y + 8} l-16 -3 M28 {eye_y + 12} l-16 2 M92 {eye_y + 8} l16 -3 '
                 f'M92 {eye_y + 12} l16 2" stroke="{whisker}" stroke-width="1.3" stroke-linecap="round"/>')
    else:
        rx, ry = (38, 35) if baby else (35, 34)
        ear_y, ear_ry = (66, 20) if baby else (60, 24)
        rot = {"sad": 34, "happy": 6}.get(mood, 16)       # ears droop when worried, perk when happy
        drop = 6 if mood == "sad" else 0
        s.append(f'<ellipse cx="22" cy="{ear_y + drop}" rx="11" ry="{ear_ry}" fill="{dark}" transform="rotate({rot} 22 {ear_y})"/>'
                 f'<ellipse cx="98" cy="{ear_y + drop}" rx="11" ry="{ear_ry}" fill="{dark}" transform="rotate({-rot} 98 {ear_y})"/>'
                 f'<ellipse cx="60" cy="66" rx="{rx}" ry="{ry}" fill="{main}"/>')
        if pattern == "patches":
            s.append(f'<path d="M30 50 q6 -18 26 -18 q-2 16 -20 26 z" fill="{P["patch_black"]}"/>'
                     f'<ellipse cx="80" cy="74" rx="8" ry="6" fill="{P["patch_brown"]}"/>')
        if patch:
            s.append(f'<path d="M60 40 q-8 14 -18 40 q18 18 36 0 q-10 -26 -18 -40z" fill="{light}"/>')
        s.append(f'<ellipse cx="60" cy="{eye_y + 17}" rx="17" ry="12" fill="{light}"/>' + eye(60 - eye_dx)
                 + eye(60 + eye_dx) + brows() + cheeks +
                 f'<ellipse cx="60" cy="{eye_y + 11}" rx="6" ry="4.2" fill="{ink}"/>'
                 f'<ellipse cx="58" cy="{eye_y + 9.6}" rx="1.8" ry="1" fill="#fff" opacity=".6"/>'
                 f'<path d="M60 {eye_y + 15} v3" stroke="{ink}" stroke-width="1.7" stroke-linecap="round"/>'
                 + mouth(eye_y + 18))
    s.append(f'<path d="M30 96 q30 12 60 0" stroke="{P["collar"]}" stroke-width="6" fill="none" '
             f'stroke-linecap="round"/><circle cx="60" cy="104" r="4.5" fill="{P["bell"]}" '
             f'stroke="{P["bell_edge"]}" stroke-width="1.2"/>')
    extra = ""
    if mood == "calm":
        extra = ('<g class="sign"><circle cx="16" cy="24" r="11" fill="#5b6ee1" stroke="#2d2a45" stroke-width="2"/>'
                 '<text x="16" y="29.5" text-anchor="middle" font-size="15" font-weight="800" fill="#fff" '
                 'font-family="Fredoka, Nunito, sans-serif">?</text></g>')
    elif mood == "sad":
        extra = ('<path class="sign" d="M101 30 q-7 10 -7 14 a7 7 0 0 0 14 0 q0 -4 -7 -14z" fill="#8fd0f5" '
                 'stroke="#2d2a45" stroke-width="1.8"/>')
    elif mood == "happy":
        extra = "".join(f'<text class="heart h{i}" x="{x}" y="{y}" text-anchor="middle" font-size="{fs}" '
                        f'fill="#f08f8f">&#9829;</text>'
                        for i, (x, y, fs) in enumerate([(24, 40, 14), (96, 34, 16), (60, 22, 12)]))
    head_cls = {"calm": "tilt", "happy": "hop", "sad": "slump"}.get(mood, "")
    return (f'<svg class="pet {mood}" viewBox="0 0 120 120" aria-hidden="true">'
            f'<g class="head {head_cls}">{"".join(s)}</g>{extra}</svg>')


MOOD_OF_LEVEL = {"Low": "happy", "Medium": "calm", "High": "sad"}   # None: not scored -> idle


def buddy_payload(animal_type, age_days, color, age_bins, level):
    """Data for app/components/buddy.html. The name and the speech bubble are not part of
    it, so typing a name does not reload the 3D frame."""
    species = animal_type if animal_type in AVATAR_BG else "Dog"
    stage = life_stage(species, age_days, age_bins)
    mood = MOOD_OF_LEVEL.get(level, "idle")
    return {"species": species, "coat": _buddy_coat(color), "mood": mood,
            "stage": "baby" if _is_baby(stage) else ("senior" if stage and stage.startswith("Senior") else "adult"),
            "tag": stage or "",
            "fallback": pet_svg(species, _is_baby(stage), color, mood), "fallback_bg": AVATAR_BG[species]}


# ----------------------------------------------------------------------
def empty_state_html(n_past):
    """The Predict result area before anything is scored: a dog and a cat asleep in
    one bed, breathing slowly, with z's drifting up (app/art/sleeping_pets.svg)."""
    return f"""
<div class="lsr-empty">
{_art("sleeping_pets.svg")}
<div class="head">No one on the card yet</div>
<p>Tell us about a new arrival on the kennel card, then press <b>Check the odds</b>.
We'll compare them with {n_past:,} cats and dogs who came before.</p>
</div>"""


# ----------------------------------------------------------------------
# Risk dial: a thick arc on a square-root scale (the same scale as the animal field, so
# low scores stay readable), the percentage in the middle, the level cut-offs as ticks.
# Styles: .lsr-dial in app/theme.css.
DIAL_CX, DIAL_CY, DIAL_R = 160, 168, 128      # SVG viewBox -10 0 340 200
DIAL_EMPTY = "#dccfbd"


def _pt(cx, cy, r, v):
    a = math.pi * (1 - math.sqrt(max(0.0, min(1.0, v))))
    return cx + r * math.cos(a), cy - r * math.sin(a)


def dial_html(p, level, flag, high, days_limit, note_html="", name=None):
    """p: probability or None (empty dial). level: Low / Medium / High or None.
    days_limit: the long-stay limit in days, for the wording. name: the animal's name
    (already HTML-escaped) for the headline, if one was given."""
    cx, cy, r = DIAL_CX, DIAL_CY, DIAL_R
    track = f"M{cx - r},{cy} A{r},{r} 0 0 1 {cx + r},{cy}"
    ticks = ""
    # The two cut-offs sit close together, so their labels point away from each other.
    for v, cut, anchor, dx in [(flag, "Medium", "end", -4), (high, "High", "start", 4)]:
        x0, y0 = _pt(cx, cy, r - 15, v)
        x1, y1 = _pt(cx, cy, r + 19, v)
        ticks += (f'<line class="tick" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}"/>'
                  f'<text class="cut" x="{x1 + dx:.1f}" y="{y1 - 4:.1f}" text-anchor="{anchor}">'
                  f'{cut} from {v * 100:.0f}%</text>')
    ends = (f'<text class="end" x="{cx - r}" y="{cy + 22}" text-anchor="middle">0%</text>'
            f'<text class="end" x="{cx + r}" y="{cy + 22}" text-anchor="middle">100%</text>')
    color = LEVEL_COLOR.get(level, DIAL_EMPTY)
    if p is None:
        fill = knob = ""
        number = '<span class="dash">—</span>'
        head, body = "Waiting for an animal", (
            "Fill in the kennel card and press <b>Check the odds</b>.")
    else:
        pos = math.sqrt(max(0.0, min(1.0, p))) * 100
        fill = (f'<path class="fill" d="{track}" pathLength="100" stroke="{color}" '
                f'style="--off:{100 - pos:.2f}"/>')
        knob = (f'<g class="knob" style="--to:{pos * 1.8:.1f}deg;transform-origin:{cx}px {cy}px">'
                f'<circle cx="{cx - r}" cy="{cy}" r="17" fill="#fff" stroke="{color}" stroke-width="4"/>'
                f'<g transform="translate({cx - r - 10.2} {cy - 11}) scale(0.85)" fill="{color}">'
                f'{PAW_PATH}</g></g>')
        # The number counts up from 0 (a CSS counter, see .lsr-dial .count in theme.css).
        number = (f'<span class="count" style="--n:{max(1, round(p * 100))}"></span>'
                  if p >= 0.01 else "&lt;1%")
        head = LEVEL_HEADLINE[level] if not name else NAMED_HEADLINE[level].format(name=name)
        body = LEVEL_BODY[level].format(days=days_limit)
    chips = "".join(
        f'<span class="chip{" on" if n == level else ""}" style="--c:{LEVEL_COLOR[n]}">'
        f'<i></i>{n}</span>' for n in LEVELS)
    # The number is HTML (a counter in ::after), so it sits over the SVG, not inside it.
    return f"""
<div class="lsr-dial" role="img" aria-label="Long-stay risk dial">
  <div class="gauge">
    <svg viewBox="-10 0 340 200"><path class="track" d="{track}"/>{fill}{ticks}{ends}{knob}</svg>
    <div class="center"><div class="num">{number}</div>
      <div class="num-sub">chance of a stay over {days_limit} days</div></div>
  </div>
  <div class="text">
    <div class="chips">{chips}</div>
    <div class="head">{head}</div>
    <div class="body">{body}</div>
    {note_html}
  </div>
</div>"""


# ----------------------------------------------------------------------
HOUSE_ICON = '<svg viewBox="0 0 24 24"><path d="M12 3 2 11h3v9h5v-6h4v6h5v-9h3z"/></svg>'


def kennel_cards_html(cards, days_limit, age_bins):
    """The Weekly list's slot animals as name tags: the animal's drawing hangs on top,
    the rank is on a collar tag, and a badge says the animal has a promotion / foster slot.
    cards: dicts with rank, id, name (may be empty), species, age (text), age_days, breed, color, intake,
    risk (0-1), level and why: [{"input", "value", "points"}, ...] (from explain_one)."""
    items = []
    for i, c in enumerate(cards):
        rows = "".join(f'<li><span><b>{html.escape(w["input"])}</b> {html.escape(w["value"])}</span>'
                       f'<em>+{w["points"]:.0f}</em></li>' for w in c["why"])
        why = rows or "<li><span>No single input stands out; the mix of traits adds up.</span></li>"
        species = c["species"] if c["species"] in AVATAR_BG else "Dog"
        stage = life_stage(species, c.get("age_days"), age_bins)
        drawing = avatar_svg(species, _is_baby(stage), c.get("color", ""))
        who = ", ".join(x for x in [c["species"], c["age"], c["id"] if c.get("name") else ""] if x)
        items.append(f"""
<article class="lsr-kc" style="--c:{LEVEL_COLOR[c['level']]};--d:{i * 70}ms;--tilt:{TILT[i % 4]}deg">
  <div class="hang" style="background:{AVATAR_BG[species]}">{drawing}</div>
  <span class="slot">{HOUSE_ICON}Slot</span>
  <span class="rank" title="Rank">{c['rank']}</span>
  <div class="id">{html.escape(c.get('name') or str(c['id']))}</div>
  <div class="who">{html.escape(who)}</div>
  <div class="breed">{html.escape(c['breed'])}</div>
  <div class="lvl">{LEVEL_HEADLINE[c['level']]}</div>
  <div class="risk"><span>{c['risk'] * 100:.0f}%</span> chance of a stay over {days_limit} days</div>
  <div class="bar"><i style="width:{max(2, c['risk'] * 100):.0f}%"></i></div>
  <ul>{why}</ul>
  <div class="intake">{html.escape(c['intake'])}</div>
</article>""")
    return f'<div class="lsr-wall">{"".join(items)}</div>'
