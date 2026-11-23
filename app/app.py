"""Shelter Long-Stay Risk - Streamlit app (layout follows the proposal Section 5 sketch).

Run from the repo root:
    uv run streamlit run app/app.py

Two screens:
  - Predict: intake form on the left; prediction card, top factors and similar
    past animals on the right.
  - Explore: filters, key facts, long-stay rate by group, length-of-stay histogram,
    "still in the shelter" curve, seasonal heatmap and the trend by intake year.

The app reads app/app_metadata.json (historical statistics, built by
src/build_app_metadata.py) and the committed model in models/ through src/predict.py
(see docs/model_interface.md). It never reads the data CSVs, so it runs on a fresh clone.

The risk percentage, risk level and top factors come from the model
(predict_one / explain_one). "Similar past animals" and the Explore screen are
historical statistics from the cleaned data.
"""

import json
import sys
from pathlib import Path

import streamlit as st

# altair and pandas take ~3 s to import on a cold start, and nothing can be drawn while
# a module-level import runs. They are only needed for charts, so they are imported inside
# the chart functions, and preloaded at the very END of the script (see the bottom of this
# file): by then the page has already been sent to the browser, so the form appears first
# and the import finishes while the user fills it in.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:    # `streamlit run app/app.py` puts only app/ on the path
    sys.path.insert(0, str(ROOT))  # needed for `from src.predict import ...`
META_PATH = ROOT / "app" / "app_metadata.json"
MODEL_PATH = ROOT / "models" / "long_stay_model.joblib"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
# Allowed age per unit, matching how ages appear in the data. "0 years" is not
# offered: animals under one year are entered in months, weeks or days.
AGE_LIMITS = {"days": (0, 6), "weeks": (1, 8), "months": (1, 11), "years": (1, 25)}
ALL = "All"

# Chart colors (single series -> one hue; text stays in ink colors).
SERIES = "#2a78d6"
REFERENCE = "#52514e"          # reference lines and the "all animals" comparison curve
SEQUENTIAL = ["#cde2fb", "#104281"]   # one hue, light -> dark (heatmap)
TRACK = "#e8f1fd"              # unfilled meter track: a lighter step of the series hue
ANIMAL_ICON = {"Dog": "🐶", "Cat": "🐱"}
# Risk level badges: status color + icon + label, never color alone.
LEVEL_BADGE = {"Low": ("green", ":material/check_circle:"),
               "Medium": ("orange", ":material/error:"),
               "High": ("red", ":material/warning:")}
CROWDING_FIELDS = {        # model input -> form label (all optional)
    "shelter_count": "Cats + dogs in the shelter now (incl. foster)",
    "shelter_count_same": "Of the same species",
    "intakes_prev_7d": "Cats + dogs taken in during the past 7 days",
}
MONTH_ABBR = [m[:3] for m in MONTHS]

st.set_page_config(page_title="Shelter Long-Stay Risk", page_icon="🐾", layout="wide")


# ----------------------------------------------------------------------
# Data helpers
@st.cache_resource      # read-only: shared across sessions, not copied on every rerun
def load_metadata(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def get_model():
    """The model bundle from src/predict.py, loaded once per server (~3 s)."""
    from src.predict import load_model
    return load_model()


@st.cache_data(show_spinner=False, max_entries=1000)
def score(record_items):
    """predict_one + explain_one for one intake (record given as sorted items so it hashes)."""
    from src.predict import explain_one, predict_one
    bundle = get_model()
    record = dict(record_items)
    result = predict_one(record, bundle)
    result.pop("similar_animals", None)    # the app shows its own, with the stay curve
    factors = []
    if result["error"] is None:
        try:
            factors = explain_one(record, bundle)
        except ValueError:                 # same validation as predict_one; nothing to explain
            factors = []
    return result, factors


def model_record(inp):
    """Map the form inputs to the field names of docs/model_interface.md."""
    record = {
        "Animal Type": inp["animal_type"], "age_days": inp["age_days"],
        "Sex upon Intake": inp["sex"], "Breed": inp["breed"], "Color": inp["color"],
        "Intake Type": inp["intake_type"], "Intake Condition": inp["intake_condition"],
        "intake_month": inp["intake_month"],
    }
    record.update({k: v for k, v in inp["crowding"].items() if v is not None})
    return record


def fmt_pct(p):
    return "<1%" if p < 0.005 else f"{p:.0%}"


def age_in_days(number, unit, unit_days):
    return number * unit_days[unit.rstrip("s")]


def age_group(days, meta):
    bins, labels = meta["age"]["group_bins_days"], meta["age"]["group_labels"]
    for upper, label in zip(bins[1:], labels):
        if upper is None or days <= upper:
            return label
    return labels[-1]


def similar_animals(inp, meta):
    """Most specific group with enough history; falls back to coarser groups."""
    t, a, i, c = inp["animal_type"], inp["age_group"], inp["intake_type"], inp["intake_condition"]
    levels = [
        ("type|age|intake|condition", f"{t}|{a}|{i}|{c}",
         f"{t.lower()}s aged {a}, intake type {i}, condition {c}"),
        ("type|age|intake", f"{t}|{a}|{i}", f"{t.lower()}s aged {a}, intake type {i}"),
        ("type|age", f"{t}|{a}", f"{t.lower()}s aged {a}"),
        ("type", t, f"all {t.lower()}s"),
    ]
    for depth, (level, key, text) in enumerate(levels):
        stats = meta["similar"][level].get(key)
        if stats:
            return stats, text, depth > 0
    return None, None, False


def fmt_days(d):
    return f"{d:.1f} days" if d < 10 else f"{d:.0f} days"


# ----------------------------------------------------------------------
# Screens
def predict_page():
    days_limit = meta["settings"]["long_stay_days"]
    dd = meta["dropdowns"]
    left, right = st.columns([1, 2], gap="large")

    with left:
        with st.container(border=True):
            heading = st.empty()
            animal_type = st.selectbox("Animal type", dd["Animal Type"], key="in_type")
            heading.markdown(f"**{ANIMAL_ICON.get(animal_type, '🐾')} Intake information**")
            c1, c2 = st.columns([1, 1])
            st.session_state.setdefault("in_unit", "years")
            with c2:
                age_unit = st.selectbox("Age unit", list(AGE_LIMITS), key="in_unit",
                                        help="Under one year: use months, weeks or days.")
            low, high = AGE_LIMITS[age_unit]
            with c1:
                age_value = st.number_input(f"Age ({low}-{high})", min_value=low, max_value=high,
                                            step=1, key=f"in_age_{age_unit}")
            sex = st.selectbox("Sex & spay/neuter", dd["Sex upon Intake"], key="in_sex")
            breed = st.selectbox("Breed", dd["Breed"][animal_type], key=f"in_breed_{animal_type}",
                                 accept_new_options=True,
                                 help="Most common breeds are listed. You can also type any "
                                      "breed as written in the shelter system, e.g. "
                                      "'Beagle Mix'.")
            color = st.selectbox("Color", dd["Color"][animal_type], key=f"in_color_{animal_type}",
                                 accept_new_options=True,
                                 help="Most common colors are listed. You can also type any "
                                      "color, e.g. 'Black/White'.")
            intake_type = st.selectbox("Intake type", dd["Intake Type"], key="in_intake")
            intake_condition = st.selectbox("Intake condition", dd["Intake Condition"],
                                            key="in_condition")
            month_name = st.selectbox("Intake month", MONTHS, key="in_month")
            with st.expander("Shelter crowding today (optional)"):
                st.caption("Leave empty to use the typical value for the intake month.")
                crowding = {k: st.number_input(label, min_value=0, max_value=5000, value=None,
                                               step=1, key=f"in_{k}")
                            for k, label in CROWDING_FIELDS.items()}
            clicked = st.button("Predict", type="primary", width="stretch")

    days = age_in_days(age_value, age_unit, meta["age"]["unit_days"])
    inputs = {
        "animal_type": animal_type, "age_days": days, "age_group": age_group(days, meta),
        "age_text": f"{age_value} {age_unit}", "sex": sex, "breed": breed, "color": color,
        "intake_type": intake_type, "intake_condition": intake_condition,
        "intake_month": MONTHS.index(month_name) + 1, "crowding": crowding,
    }
    if clicked:
        st.session_state["predicted_inputs"] = inputs
        st.toast(f"Results updated for a {age_value} {age_unit} old "
                 f"{animal_type.lower()}.", icon=ANIMAL_ICON.get(animal_type, "🐾"))
    shown = st.session_state.get("predicted_inputs")

    with right:
        if shown is None:
            st.info("Fill in the intake information and click **Predict**.")
        elif shown != inputs:
            st.caption("⚠️ The inputs changed. Click **Predict** again to update the results.")

        result = factors = None
        if shown is not None:
            with st.spinner("Scoring..."):
                result, factors = score(tuple(sorted(model_record(shown).items())))
        prediction_card(shown, result, days_limit)

        f1, f2 = st.columns(2)
        with f1, st.container(border=True, height="stretch"):
            top_factors(shown, result, factors)
        with f2, st.container(border=True, height="stretch"):
            st.markdown("**Similar past animals**")
            if shown is None:
                st.caption("Shown after you click Predict.")
            else:
                stats, text, fell_back = similar_animals(shown, meta)
                if stats is None:
                    st.caption("Not enough past intakes to compare.")
                else:
                    st.caption(f"Past intakes of {text}.")
                    st.markdown(f"**Median stay: {fmt_days(stats['median_days'])} | "
                                f"{stats['long_stay_rate']:.0%} > {days_limit} days**")
                    st.caption(f"Based on {stats['n']:,} past intakes; "
                               f"{stats['within_1_day']:.0%} left within 1 day.")
                    if fell_back:
                        st.caption("Fewer than "
                                   f"{meta['settings']['similar_min_n']} past intakes matched "
                                   "all four traits, so a broader group is shown.")

        if shown is not None and stats is not None:
            t = shown["animal_type"]
            with st.container(border=True):
                st.markdown(f"**{ANIMAL_ICON.get(t, '🐾')} How long similar animals stayed**")
                curves = [("Similar animals", stats["survival"], SERIES)]
                everyone = meta["similar"]["type"].get(t)
                if everyone and everyone is not stats:
                    curves.append((f"All {t.lower()}s", everyone["survival"], REFERENCE))
                st.caption(f"Share of past intakes still in the shelter after each day. "
                           f"Dashed line: day {days_limit}. Hover to read any day.")
                survival_chart(curves, days_limit, height=300)

        st.markdown("**Flow of one session**")
        steps = ["1. Enter intake info", "2. Click Predict",
                 "3. Read risk, factors and similar cases",
                 "4. Decide: add to foster / promotion list"]
        for col, step in zip(st.columns(4), steps):
            with col, st.container(border=True, height="stretch"):
                st.caption(step)

    if shown is not None:
        with st.expander("Inputs sent to the model (for debugging)"):
            st.json({"record": model_record(shown), "result": result, "factors": factors})


def prediction_card(shown, result, days_limit):
    with st.container(border=True):
        p1, p2 = st.columns([3, 2])
        if shown is None or result["error"]:
            with p1:
                st.caption("Prediction")
                st.markdown("## Long-stay risk: —")
                st.caption(f"probability of staying longer than {days_limit} days")
            with p2:
                st.caption("Risk level")
                st.markdown(":gray-badge[Low] :gray-badge[Medium] :gray-badge[High]")
            if result is not None and result["error"]:
                st.error(f"Could not score this intake: {result['error']}")
            return

        bundle = get_model()               # already loaded by score()
        flag, high = bundle["threshold_flag"], bundle["threshold_high"]
        p, level = result["long_stay_probability"], result["risk_level"]
        t = shown["animal_type"]
        everyone = meta["similar"]["type"].get(t)
        with p1:
            st.caption("Prediction")
            st.markdown(f"## Long-stay risk: {fmt_pct(p)}")
            st.caption(f"estimated probability of staying longer than {days_limit} days")
        with p2:
            st.caption("Risk level")
            badges = []
            for name, (color, icon) in LEVEL_BADGE.items():
                badges.append(f":{color}-badge[{icon} {name}]" if name == level
                              else f":gray-badge[{name}]")
            st.markdown(" ".join(badges))
        risk_meter(p, flag, high, everyone["long_stay_rate"] if everyone else None,
                   f"all {t.lower()}s")
        st.caption(
            "Medium starts at the cut-off that best separates long from short stays; at High, "
            f"about half of past animals scored that high stayed over {days_limit} days. "
            "Trained on 2013-2025 intakes; in 2023-2024, when long stays "
            "became more common, the model's probabilities ran low, so read the ranking "
            "more than the exact number.")
        if result["crowding_filled"]:
            st.caption(":material/info: Shelter crowding not entered: the typical value for "
                       f"{MONTHS[shown['intake_month'] - 1]} was used.")
        if shown["sex"] == "Unknown":
            note = meta["notes"]["sex_unknown"]
            st.info(
                f"**Sex unknown:** of {note['n']:,} past intakes with unknown sex, "
                f"{note['transfer_share']:.0%} were transferred to another organization and "
                f"{note['within_1_day']:.0%} left within a day. A low risk here usually means "
                "a fast transfer, not a quick adoption.", icon=":material/info:")


def risk_meter(p, flag, high, average, average_label):
    draw(risk_meter_spec(p, flag, high, average, average_label))


@st.cache_data(show_spinner=False, max_entries=1000)
def risk_meter_spec(p, flag, high, average, average_label):
    """Probability as a filled bar on a 0-100% track, with the two level cut-offs
    (labels below the bar) and the species average (label above it)."""
    import altair as alt
    import pandas as pd

    # Vertical layout in pixels: average label (top), bar, cut-off labels (bottom).
    bar_top, bar_bottom = 24, 40
    pct = p * 100
    bar = dict(y=alt.value(bar_top), y2=alt.value(bar_bottom))
    track = alt.Chart(pd.DataFrame({"x0": [0], "x1": [100]})).mark_bar(
        color=TRACK, cornerRadius=4).encode(
        x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 100]), axis=None), x2="x1:Q", **bar)
    fill = alt.Chart(pd.DataFrame({"x0": [0], "x1": [max(pct, 0.8)], "p": [pct]})).mark_bar(
        color=SERIES, cornerRadius=4).encode(
        x="x0:Q", x2="x1:Q", **bar,
        tooltip=[alt.Tooltip("p:Q", title="Long-stay risk (%)", format=".1f")])
    # The two cut-offs are close, so the Medium label sits left of its line and the
    # High label right of its line.
    cuts = pd.DataFrame({"x": [flag * 100, high * 100],
                         "label": [f"Medium from {flag:.0%}", f"High from {high:.0%}"],
                         "align": ["right", "left"], "dx": [-4, 4]})
    cut_rules = alt.Chart(cuts).mark_rule(color=REFERENCE, strokeDash=[3, 3],
                                          strokeWidth=1.5).encode(
        x="x:Q", y=alt.value(bar_top - 2), y2=alt.value(bar_bottom + 12),
        tooltip=[alt.Tooltip("label:N", title="Risk level")])
    cut_text = [alt.Chart(cuts.iloc[[k]]).mark_text(
        align=cuts["align"][k], baseline="middle", dx=int(cuts["dx"][k]),
        color="#52514e", fontSize=11).encode(x="x:Q", y=alt.value(bar_bottom + 8), text="label:N")
        for k in range(len(cuts))]
    layers = [track, fill, cut_rules, *cut_text]
    if average is not None:
        avg = pd.DataFrame({"x": [average * 100],
                            "label": [f"Average for {average_label}: {average:.0%}"]})
        layers.append(alt.Chart(avg).mark_rule(color="#0b0b0b", strokeWidth=2).encode(
            x="x:Q", y=alt.value(bar_top - 12), y2=alt.value(bar_bottom + 2),
            tooltip=[alt.Tooltip("label:N", title=" ")]))
        layers.append(alt.Chart(avg).mark_text(align="left", baseline="middle", dx=4,
                                               color="#0b0b0b", fontSize=11).encode(
            x="x:Q", y=alt.value(bar_top - 10), text="label:N"))
    return alt.layer(*layers).properties(height=56).configure_view(stroke=None).to_dict()


FACTOR_VALUE = {
    "age": lambda v, s: s["age_text"],
    "shelter crowding": lambda v, s: f"{v:,.0f} animals in the shelter",
}


def top_factors(shown, result, factors):
    st.markdown("**Top factors**")
    if shown is None:
        st.caption("Shown after you click Predict.")
        return
    if result["error"]:
        st.caption("Not available for this input.")
        return
    if not factors:
        st.caption("None of the inputs raises this animal's risk above that of a typical "
                   "intake (2-year-old neutered male stray in Normal condition, usual "
                   "crowding for the month).")
        return
    for f in factors:
        value = FACTOR_VALUE.get(f["input"], lambda v, s: v)(f["value"], shown)
        pts = f["raises_probability_by"] * 100
        pts_text = f"{pts:.1f}" if pts < 10 else f"{pts:.0f}"
        st.markdown(f"- **{f['input'].capitalize()}**: {value} (+{pts_text} points)")
    st.caption("How much each input raises the risk compared with a typical intake "
               "(2-year-old neutered male stray in Normal condition, usual crowding). "
               "This describes the model, not the causes of long stays, and is "
               "approximate because inputs interact.")


def explore_page():
    days_limit = meta["settings"]["long_stay_days"]
    st.markdown("**Filters**")
    f1, f2, f3 = st.columns(3)
    t = f1.selectbox("Animal type", [ALL] + meta["dropdowns"]["Animal Type"], key="ex_type")
    a = f2.selectbox("Age group", [ALL] + meta["age"]["group_labels"], key="ex_age")
    i = f3.selectbox("Intake type", [ALL] + meta["dropdowns"]["Intake Type"], key="ex_intake")

    s = meta["explore"].get(f"{t}|{a}|{i}")
    if s is None:
        st.info(f"Fewer than {meta['settings']['min_group_n']} past intakes match this "
                "selection. Try a broader filter.")
        return

    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Intakes", f"{s['n']:,}")
        k2.metric("Median stay", fmt_days(s["median_days"]))
        k3.metric("Leave within 1 day", f"{s['within_1_day']:.1%}")
        k4.metric(f"Stay > {days_limit} days", f"{s['long_stay_rate']:.1%}")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown("**Long-stay rate by group**")
        dim = st.selectbox("Group by", list(s["by_group"]), label_visibility="collapsed",
                           key="ex_dim")
        import pandas as pd
        rows = pd.DataFrame(s["by_group"][dim])
        if rows.empty:
            st.info(f"No group in this selection has {meta['settings']['min_group_n']} or "
                    "more past intakes. Try a broader filter.")
        else:
            group_rate_chart(rows, dim, s, days_limit)

    with c2, st.container(border=True):
        length_of_stay_chart(s, days_limit)

    c3, c4 = st.columns(2, gap="large")
    with c3, st.container(border=True):
        st.markdown("**Still in the shelter after X days**")
        st.caption(f"Share of this selection still in the shelter after each day. "
                   f"Dashed line: day {days_limit}. Hover to read any day.")
        survival_chart([("This selection", s["survival"], SERIES)], days_limit, height=300)
    with c4, st.container(border=True):
        st.markdown("**Seasons: long-stay rate by intake month**")
        st.caption(f"Rows are age groups, so the age filter does not apply here. "
                   f"Darker = more animals staying > {days_limit} days. Blank cells have "
                   f"fewer than {meta['settings']['min_group_n']} intakes.")
        seasonal_heatmap(meta["seasonal"][f"{t}|{i}"], days_limit)

    with st.container(border=True):
        st.markdown("**Long-stay rate by year of intake**")
        partial = meta["settings"]["partial_years"]
        st.caption(
            f"Share of intakes staying > {days_limit} days, by intake year. "
            f"Years with incomplete data ({', '.join(map(str, partial))}) are left out. "
            "Recent years can read slightly low: animals still in the shelter when the data "
            "ends have no outcome yet and are not counted.")
        trend_chart(s["by_year"], partial, days_limit)


# Charts are built with Altair, but Altair validates every spec against the Vega-Lite JSON
# schema, which took ~0.3 s per Explore run. So each *_spec function returns the finished
# spec as a plain dict and is cached by its inputs; draw() sends that dict straight to
# st.vega_lite_chart. A page switch or a repeated filter then skips Altair entirely.
def draw(spec):
    st.vega_lite_chart(spec, width="stretch")


@st.cache_data(show_spinner=False, max_entries=500)
def group_rate_spec(rows, dim, order, overall_rate, days_limit):
    import altair as alt
    import pandas as pd

    bars = alt.Chart(rows).mark_bar(color=SERIES, cornerRadiusEnd=4, size=14).encode(
        y=alt.Y("label:N", sort=list(order), title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("rate_pct:Q", title=f"% staying > {days_limit} days"),
        tooltip=[alt.Tooltip("label:N", title=dim),
                 alt.Tooltip("rate_pct:Q", title="Long-stay rate (%)", format=".1f"),
                 alt.Tooltip("n:Q", title="Intakes", format=",")],
    )
    ref = alt.Chart(pd.DataFrame({"x": [overall_rate * 100]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q")
    return (bars + ref).properties(height=max(180, 36 * len(rows))).to_dict()


def group_rate_chart(rows, dim, s, days_limit):
    rows["rate_pct"] = rows["long_stay_rate"] * 100
    if dim == "Intake month":
        rows["label"] = rows["value"].map(lambda m: MONTHS[int(m) - 1][:3])
        order = list(rows["label"])
    elif dim == "Age group":
        rows["label"] = rows["value"]
        order = [g for g in meta["age"]["group_labels"] if g in set(rows["value"])]
    else:
        rows["label"] = rows["value"]
        order = list(rows.sort_values("long_stay_rate", ascending=False)["label"])
    st.caption(f"Share staying longer than {days_limit} days. "
               f"Dashed line: {s['long_stay_rate']:.1%} for the whole selection.")
    draw(group_rate_spec(rows[["label", "rate_pct", "n"]], dim, order, s["long_stay_rate"],
                         days_limit))
    with st.expander("Show as table"):
        st.dataframe(rows[["label", "rate_pct", "n"]].rename(columns={
            "label": dim, "rate_pct": "Long-stay rate (%)", "n": "Intakes"}).round(1),
            hide_index=True, width="stretch")


def survival_frame(curves):
    import pandas as pd
    return pd.concat([pd.DataFrame({"day": range(len(values)), "pct": [v * 100 for v in values],
                                    "series": label}) for label, values, _ in curves])


def survival_chart(curves, days_limit, height):
    """Lines of 'share still in the shelter' vs day, with a hover crosshair."""
    draw(survival_spec(curves, days_limit, height))
    with st.expander("Show as table"):
        data = survival_frame(curves)
        wide = data[data["day"] % 5 == 0].pivot(index="day", columns="series", values="pct")
        st.dataframe(wide[[c[0] for c in curves]].round(1).reset_index(), hide_index=True,
                     width="stretch")


@st.cache_data(show_spinner=False, max_entries=500)
def survival_spec(curves, days_limit, height):
    import altair as alt
    import pandas as pd

    data = survival_frame(curves)
    labels = [c[0] for c in curves]
    color = alt.Color("series:N", scale=alt.Scale(domain=labels, range=[c[2] for c in curves]),
                      legend=alt.Legend(orient="bottom", title=None) if len(curves) > 1 else None)
    hover = alt.selection_point(fields=["day"], nearest=True, on="pointerover", empty=False,
                                clear="pointerout")
    base = alt.Chart(data).encode(
        x=alt.X("day:Q", title="Days since intake",
                axis=alt.Axis(values=list(range(0, len(curves[0][1]), 10)))),
        y=alt.Y("pct:Q", title="% still in shelter", scale=alt.Scale(domain=[0, 100])),
        color=color)
    lines = base.mark_line(strokeWidth=2)
    hit = base.mark_point(size=150, opacity=0).add_params(hover)    # bigger hover target
    dots = base.mark_point(size=60, filled=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("series:N", title=" "), alt.Tooltip("day:Q", title="Day"),
                 alt.Tooltip("pct:Q", title="% still in shelter", format=".1f")])
    cross = alt.Chart(data).mark_rule(color=REFERENCE, strokeWidth=1).encode(
        x="day:Q").transform_filter(hover)
    threshold = alt.Chart(pd.DataFrame({"x": [days_limit]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q")
    # Direct label: the value at the threshold day for the first (main) series.
    at_limit = curves[0][1][days_limit] * 100
    label = pd.DataFrame({"x": [days_limit], "y": [min(at_limit + 25, 92)], "y0": [at_limit],
                          "t": [f"{at_limit:.0f}% still there on day {days_limit}"]})
    marker = alt.Chart(label).mark_point(filled=True, size=60, color=curves[0][2]).encode(
        x="x:Q", y="y0:Q")
    note = alt.Chart(label).mark_text(align="left", dx=6, color="#0b0b0b", fontSize=12,
                                      fontWeight="bold").encode(x="x:Q", y="y:Q", text="t:N")
    return (lines + threshold + cross + hit + dots + marker + note).properties(
        height=height).to_dict()


def seasonal_heatmap(rows_by_age, days_limit):
    import pandas as pd

    records = [{"age": age, "month": MONTH_ABBR[int(r["value"]) - 1], "rate_pct":
                r["long_stay_rate"] * 100, "n": r["n"]}
               for age, rows in rows_by_age.items() for r in rows]
    if not records:
        st.info("Not enough intakes in this selection.")
        return
    data = pd.DataFrame(records)
    order = list(rows_by_age)
    draw(seasonal_spec(data, order, days_limit))
    with st.expander("Show as table"):
        wide = data.pivot(index="age", columns="month", values="rate_pct")
        wide = wide.reindex(index=[a for a in order if a in wide.index],
                            columns=[m for m in MONTH_ABBR if m in wide.columns])
        st.dataframe(wide.round(1), width="stretch")


@st.cache_data(show_spinner=False, max_entries=500)
def seasonal_spec(data, order, days_limit):
    import altair as alt

    chart = alt.Chart(data).mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=3).encode(
        x=alt.X("month:N", sort=MONTH_ABBR, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("age:N", sort=order, title=None, axis=alt.Axis(labelLimit=160)),
        color=alt.Color("rate_pct:Q", title=f"% > {days_limit} days",
                        scale=alt.Scale(range=SEQUENTIAL, domainMin=0),
                        legend=alt.Legend(orient="bottom", gradientLength=220)),
        tooltip=[alt.Tooltip("age:N", title="Age group"), alt.Tooltip("month:N", title="Month"),
                 alt.Tooltip("rate_pct:Q", title="Long-stay rate (%)", format=".1f"),
                 alt.Tooltip("n:Q", title="Intakes", format=",")],
    )
    return chart.properties(height=300).to_dict()


def trend_chart(by_year, partial_years, days_limit):
    import pandas as pd

    data = pd.DataFrame([r for r in by_year if r["year"] not in partial_years])
    if len(data) < 2:
        st.info("Not enough complete years in this selection.")
        return
    data["rate_pct"] = data["long_stay_rate"] * 100
    data["year_str"] = data["year"].astype(str)
    draw(trend_spec(data, days_limit))
    with st.expander("Show as table"):
        st.dataframe(data[["year_str", "rate_pct", "n"]].rename(columns={
            "year_str": "Year", "rate_pct": "Long-stay rate (%)", "n": "Intakes"}).round(1),
            hide_index=True, width="stretch")


@st.cache_data(show_spinner=False, max_entries=500)
def trend_spec(data, days_limit):
    import altair as alt
    import pandas as pd

    hover = alt.selection_point(fields=["year"], nearest=True, on="pointerover", empty=False,
                                clear="pointerout")
    base = alt.Chart(data).encode(
        x=alt.X("year:O", title="Year of intake", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate_pct:Q", title=f"% staying > {days_limit} days",
                scale=alt.Scale(zero=True)))
    line = base.mark_line(color=SERIES, strokeWidth=2)
    points = base.mark_point(color=SERIES, filled=True, size=70).add_params(hover).encode(
        size=alt.condition(hover, alt.value(140), alt.value(70)),
        tooltip=[alt.Tooltip("year_str:N", title="Year"),
                 alt.Tooltip("rate_pct:Q", title="Long-stay rate (%)", format=".1f"),
                 alt.Tooltip("n:Q", title="Intakes", format=",")])
    layers = [line, points]
    if 2020 in set(data["year"]):
        mark = pd.DataFrame({"year": [2020], "label": ["2020: COVID-19, intakes fell sharply"]})
        layers.append(alt.Chart(mark).mark_rule(color=REFERENCE, strokeDash=[4, 4]).encode(
            x="year:O"))
        layers.append(alt.Chart(mark).mark_text(align="left", dx=6, y=8, color="#52514e",
                                                fontSize=11).encode(x="year:O", text="label:N"))
    return alt.layer(*layers).properties(height=260).to_dict()


def length_of_stay_chart(s, days_limit):
    import pandas as pd

    st.markdown("**Length-of-stay distribution (days)**")
    step, top = meta["settings"]["hist_step_days"], meta["settings"]["hist_max_days"]
    counts = s["histogram"]["counts"]
    hist = pd.DataFrame({"start": range(0, top, step), "count": counts})
    hist["end"] = hist["start"] + step
    hist["range"] = hist["start"].astype(str) + "-" + hist["end"].astype(str) + " days"
    hist["x0"], hist["x1"] = hist["start"] + 0.3, hist["end"] - 0.3   # small gap between bars
    over = s["histogram"]["over_max"]
    st.caption(f"Dashed line: {days_limit}-day threshold. "
               f"{over:,} stays longer than {top} days ({over / s['n']:.1%}) are not shown.")
    draw(length_of_stay_spec(hist, step, top, days_limit))
    with st.expander("Show as table"):
        st.dataframe(hist[["range", "count"]].rename(
            columns={"range": "Stay", "count": "Intakes"}), hide_index=True,
            width="stretch")


@st.cache_data(show_spinner=False, max_entries=500)
def length_of_stay_spec(hist, step, top, days_limit):
    import altair as alt
    import pandas as pd

    bars = alt.Chart(hist).mark_bar(color=SERIES, cornerRadiusTopLeft=4,
                                    cornerRadiusTopRight=4).encode(
        x=alt.X("x0:Q", title="Days in shelter", scale=alt.Scale(domain=[0, top]),
                axis=alt.Axis(values=list(range(0, top + 1, 10)))),
        x2="x1:Q",
        y=alt.Y("count:Q", title="Intakes", scale=alt.Scale(zero=True)),
        y2=alt.datum(0),
        tooltip=[alt.Tooltip("range:N", title="Stay"),
                 alt.Tooltip("count:Q", title="Intakes", format=",")],
    )
    ref = alt.Chart(pd.DataFrame({"x": [days_limit]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q")
    return (bars + ref).properties(height=300).to_dict()


# ----------------------------------------------------------------------
if not META_PATH.exists():
    st.error("App data not found (`app/app_metadata.json`). From the repo root, run "
             "`uv run python src/prepare_pet_data.py`, then "
             "`uv run python src/build_app_metadata.py`.")
    st.stop()
if not MODEL_PATH.exists():
    st.error("Model not found (`models/long_stay_model.joblib`). It is committed in git; "
             "to rebuild it, see the Model section of the README.")
    st.stop()
meta = load_metadata(META_PATH)

# Streamlit drops the state of widgets that are not drawn in a run, which would reset
# the Predict inputs after a visit to Explore (and vice versa). Re-assigning the
# keys at the top of each run keeps them.
for k in list(st.session_state):
    if k.startswith(("in_", "ex_")):
        st.session_state[k] = st.session_state[k]

# Header bar as in the sketch: title on the left, Predict / Explore on the right.
h1, h2 = st.columns([3, 1], vertical_alignment="center")
h1.markdown("## Shelter Long-Stay Risk")
screen = h2.segmented_control("Screen", ["Predict", "Explore"], default="Predict",
                              key="screen", label_visibility="collapsed", width="stretch")
st.divider()
if screen == "Explore":
    explore_page()
else:                      # None (clicking the selected button again) also shows Predict
    predict_page()

v = meta["version"]
st.divider()
st.caption(
    f"Data: {v['source_rows']:,} cat and dog intakes at the Austin Animal Center "
    f"({v['intake_from']} to {v['intake_to']}), City of Austin Open Data. "
    f"App data built {v['generated_at']} - **{v['status']}**. "
    "Historical statistics and model estimates do not replace the judgment of shelter staff."
)

# Preload the chart libraries and the model after the page has been drawn (first run
# only; afterwards they are cached and this is a no-op), so the first Predict is fast.
if "altair" not in sys.modules:
    import altair  # noqa: F401
    import pandas  # noqa: F401
if MODEL_PATH.exists():
    get_model()
