"""Shelter Long-Stay Risk - Streamlit app (layout follows the proposal Section 5 sketch).

Run from the repo root:
    uv run streamlit run app/app.py

Two screens:
  - Predict: intake form on the left; prediction card, top factors and similar
    past animals on the right.
  - Explore: filters, key facts, long-stay rate by group, length-of-stay histogram,
    "still in the shelter" curve, seasonal heatmap and the trend by intake year.

The app reads only app/app_metadata.json (built by src/build_app_metadata.py),
never the data CSVs, so it runs on a fresh clone.

Status: NO MODEL IS CONNECTED YET. The risk percentage, risk level and top factors
are placeholders. "Similar past animals" and the whole Explore screen are real
historical statistics. The model will be plugged in once the team agrees on the
shared feature code (src/features.py) and the saved model format.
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

META_PATH = Path(__file__).resolve().parent / "app_metadata.json"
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
ANIMAL_ICON = {"Dog": "🐶", "Cat": "🐱"}
MONTH_ABBR = [m[:3] for m in MONTHS]

st.set_page_config(page_title="Shelter Long-Stay Risk", page_icon="🐾", layout="wide")


# ----------------------------------------------------------------------
# Data helpers
@st.cache_resource      # read-only: shared across sessions, not copied on every rerun
def load_metadata(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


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
                                 help="Most common breeds; others are grouped as "
                                      "'Other breed' (temporary list).")
            color = st.selectbox("Color", dd["Color"][animal_type], key=f"in_color_{animal_type}",
                                 help="Most common colors; others are grouped as "
                                      "'Other color' (temporary list).")
            intake_type = st.selectbox("Intake type", dd["Intake Type"], key="in_intake")
            intake_condition = st.selectbox("Intake condition", dd["Intake Condition"],
                                            key="in_condition")
            month_name = st.selectbox("Intake month", MONTHS, key="in_month")
            clicked = st.button("Predict", type="primary", width="stretch")

    days = age_in_days(age_value, age_unit, meta["age"]["unit_days"])
    inputs = {
        "animal_type": animal_type, "age_days": days, "age_group": age_group(days, meta),
        "sex": sex, "breed": breed, "color": color, "intake_type": intake_type,
        "intake_condition": intake_condition, "intake_month": MONTHS.index(month_name) + 1,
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

        # Prediction card (placeholder until the model is connected)
        with st.container(border=True):
            p1, p2 = st.columns([3, 2])
            with p1:
                st.caption("Prediction")
                st.markdown("## Long-stay risk: —")
                st.caption(f"probability of staying longer than {days_limit} days")
            with p2:
                st.caption("Risk level")
                st.markdown(":gray-badge[Low] :gray-badge[Medium] :gray-badge[High]")
            st.warning("**Placeholder:** the model is not connected yet, so no risk is shown.")

        f1, f2 = st.columns(2)
        with f1, st.container(border=True, height="stretch"):
            st.markdown("**Top factors**")
            st.caption("Placeholder: once the model is connected, this lists the three "
                       "inputs that raise or lower this animal's risk the most.")
            for k in range(1, 4):
                st.markdown(f"- Factor {k} (—)")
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
                                   f"{meta['settings']['min_group_n']} past intakes matched "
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
            st.json(shown)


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


def group_rate_chart(rows, dim, s, days_limit):
    import altair as alt
    import pandas as pd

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
    bars = alt.Chart(rows).mark_bar(color=SERIES, cornerRadiusEnd=4, size=14).encode(
        y=alt.Y("label:N", sort=order, title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("rate_pct:Q", title=f"% staying > {days_limit} days"),
        tooltip=[alt.Tooltip("label:N", title=dim),
                 alt.Tooltip("rate_pct:Q", title="Long-stay rate (%)", format=".1f"),
                 alt.Tooltip("n:Q", title="Intakes", format=",")],
    )
    ref = alt.Chart(pd.DataFrame({"x": [s["long_stay_rate"] * 100]})).mark_rule(
        color=REFERENCE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q")
    st.altair_chart((bars + ref).properties(height=max(180, 36 * len(rows))),
                    width="stretch")
    with st.expander("Show as table"):
        st.dataframe(rows[["label", "rate_pct", "n"]].rename(columns={
            "label": dim, "rate_pct": "Long-stay rate (%)", "n": "Intakes"}).round(1),
            hide_index=True, width="stretch")


def survival_chart(curves, days_limit, height):
    import altair as alt
    import pandas as pd

    """Lines of 'share still in the shelter' vs day, with a hover crosshair."""
    frames = []
    for label, values, _ in curves:
        frames.append(pd.DataFrame({"day": range(len(values)), "pct": [v * 100 for v in values],
                                    "series": label}))
    data = pd.concat(frames)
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
    st.altair_chart((lines + threshold + cross + hit + dots + marker + note).properties(
        height=height),
                    width="stretch")
    with st.expander("Show as table"):
        wide = data[data["day"] % 5 == 0].pivot(index="day", columns="series", values="pct")
        st.dataframe(wide[labels].round(1).reset_index(), hide_index=True, width="stretch")


def seasonal_heatmap(rows_by_age, days_limit):
    import altair as alt
    import pandas as pd

    records = [{"age": age, "month": MONTH_ABBR[int(r["value"]) - 1], "rate_pct":
                r["long_stay_rate"] * 100, "n": r["n"]}
               for age, rows in rows_by_age.items() for r in rows]
    if not records:
        st.info("Not enough intakes in this selection.")
        return
    data = pd.DataFrame(records)
    order = list(rows_by_age)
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
    st.altair_chart(chart.properties(height=300), width="stretch")
    with st.expander("Show as table"):
        wide = data.pivot(index="age", columns="month", values="rate_pct")
        wide = wide.reindex(index=[a for a in order if a in wide.index],
                            columns=[m for m in MONTH_ABBR if m in wide.columns])
        st.dataframe(wide.round(1), width="stretch")


def trend_chart(by_year, partial_years, days_limit):
    import altair as alt
    import pandas as pd

    data = pd.DataFrame([r for r in by_year if r["year"] not in partial_years])
    if len(data) < 2:
        st.info("Not enough complete years in this selection.")
        return
    data["rate_pct"] = data["long_stay_rate"] * 100
    data["year_str"] = data["year"].astype(str)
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
    st.altair_chart(alt.layer(*layers).properties(height=260), width="stretch")
    with st.expander("Show as table"):
        st.dataframe(data[["year_str", "rate_pct", "n"]].rename(columns={
            "year_str": "Year", "rate_pct": "Long-stay rate (%)", "n": "Intakes"}).round(1),
            hide_index=True, width="stretch")


def length_of_stay_chart(s, days_limit):
    import altair as alt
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
    st.altair_chart((bars + ref).properties(height=300), width="stretch")
    with st.expander("Show as table"):
        st.dataframe(hist[["range", "count"]].rename(
            columns={"range": "Stay", "count": "Intakes"}), hide_index=True,
            width="stretch")


# ----------------------------------------------------------------------
if not META_PATH.exists():
    st.error("App data not found (`app/app_metadata.json`). From the repo root, run "
             "`uv run python src/prepare_pet_data.py`, then "
             "`uv run python src/build_app_metadata.py`.")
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

# Preload the chart libraries after the page has been drawn (first run only; afterwards
# they are already in sys.modules and this is a no-op).
if "altair" not in sys.modules:
    import altair  # noqa: F401
    import pandas  # noqa: F401
