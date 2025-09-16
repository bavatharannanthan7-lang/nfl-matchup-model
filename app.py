# app.py — PlayerProp: Upcoming Games → Matchups (traits) + Defense-Aware Projections
# Requires: streamlit, requests, pandas, numpy, matplotlib
# Uses your model functions from coverage_matchup_v4.py:
#   - score_tags_vs_coverage(tag_list, zone, man)
#   - pick_basis_row(coverage_row_dict, basis)  -> (zone, man, basis_used, msg)
#   - rushing_outlook(def_team, run_df, runyear) -> (percentile, summary, td_pct)

from __future__ import annotations

import io
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import streamlit as st

# ==== import your model helpers ====
from coverage_matchup_v4 import score_tags_vs_coverage, rushing_outlook, pick_basis_row

st.set_page_config(page_title="PlayerProp — Matchups & Projections", page_icon="🏈", layout="wide")

# -------------------------------------------------------------------------
# ESPN schedule helpers (upcoming 0–14 days)
# -------------------------------------------------------------------------
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"

def _parse_site_payload(payload: dict) -> list[dict]:
    out = []
    if not payload: return out
    for ev in payload.get("events", []) or []:
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors") or []
        home = next((c for c in comps if c.get("homeAway") == "home"), None)
        away = next((c for c in comps if c.get("homeAway") == "away"), None)

        def _name(c):
            if not c: return "TBD"
            t = c.get("team") or {}
            return t.get("displayName") or t.get("name") or "TBD"

        def _abbr(c):
            if not c: return "TBD"
            t = c.get("team") or {}
            return t.get("abbreviation") or "TBD"

        date_iso = ev.get("date")
        try:
            start_dt = datetime.fromisoformat(date_iso.replace("Z", "+00:00"))
        except Exception:
            start_dt = None

        status = (ev.get("status") or {}).get("type") or {}
        short  = status.get("shortDetail") or status.get("description") or ""

        out.append({
            "start_utc": start_dt,
            "away_name": _name(away),
            "away_abbr": _abbr(away),
            "home_name": _name(home),
            "home_abbr": _abbr(home),
            "status": short,
        })
    return out

@st.cache_data(ttl=180)
def get_upcoming_games(days_ahead: int = 7) -> pd.DataFrame:
    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Referer": "https://www.espn.com/"})
    def _call(params: dict, timeout=4):
        try:
            r = session.get(ESPN_URL, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    rows = []
    now_utc = datetime.now(timezone.utc)
    start_floor = now_utc - timedelta(hours=6)                # include in-progress / just started
    cutoff_utc = now_utc + timedelta(days=days_ahead)

    raw = []
    head = _call({})
    if head:
        season = head.get("season", {}) or {}
        week_obj = head.get("week", {}) or {}
        year = season.get("year")
        stype = season.get("type")
        season_type = stype.get("type", 2) if isinstance(stype, dict) else (stype if isinstance(stype, int) else 2)
        cur_week = week_obj.get("number") or 1
        for wk in [cur_week, cur_week + 1]:
            js = _call({"year": year, "seasontype": season_type, "week": wk})
            raw.extend(_parse_site_payload(js))

    for i in range(min(days_ahead, 7) + 1):
        d = datetime.now().date() + timedelta(days=i)
        js = _call({"dates": d.strftime("%Y%m%d")})
        raw.extend(_parse_site_payload(js))

    seen = set()
    for e in raw:
        su = e.get("start_utc")
        if not su: continue
        if not (start_floor <= su <= cutoff_utc): continue
        key = (su, e.get("away_abbr"), e.get("home_abbr"))
        if key in seen: continue
        seen.add(key)
        rows.append({
            "Kickoff": su.astimezone().strftime("%Y-%m-%d %H:%M"),
            "Away": e.get("away_name","TBD"), "Away Key": (e.get("away_abbr","TBD") or "").upper(),
            "Home": e.get("home_name","TBD"), "Home Key": (e.get("home_abbr","TBD") or "").upper(),
            "Status": e.get("status",""),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Kickoff","Away"])
        df["Label"] = df["Away"] + " (" + df["Away Key"] + ") @ " + df["Home"] + " (" + df["Home Key"] + ") — " + df["Kickoff"]
    return df

# -------------------------------------------------------------------------
# load your CSVs once (cached)
# -------------------------------------------------------------------------
@st.cache_data
def load_model_data():
    cov = pd.read_csv("coverage_tendencies_MASTER.csv")
    ros = pd.read_csv("rosters_with_traits.csv")
    run_df = pd.read_csv("run_defense_metrics_2024_2025_FINAL.csv")
    try:
        qbs = pd.read_csv("qb_traits.csv")
    except Exception:
        qbs = pd.DataFrame(columns=["qb_team","player","tags"])

    # normalize keys
    if "def_team" in cov: cov["def_team"] = cov["def_team"].str.upper()
    if "off_team" in ros: ros["off_team"] = ros["off_team"].str.upper()
    if "pos" in ros: ros["pos"] = ros["pos"].str.upper()
    if "def_team" in run_df: run_df["def_team"] = run_df["def_team"].str.upper()
    if "qb_team" in qbs: qbs["qb_team"] = qbs["qb_team"].str.upper()
    return cov, ros, run_df, qbs

cov, ros, run_df, qb_df = load_model_data()

# -------------------------------------------------------------------------
# safe coverage selection (handles NaN; normalizes; 50/50 fallback)
# -------------------------------------------------------------------------
def _safe_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan

def safe_pick_basis(crow_dict: dict, basis_choice: str):
    # 1) try requested
    try:
        z, m, used, msg = pick_basis_row(crow_dict, basis_choice)
    except Exception:
        z = m = np.nan
        used = basis_choice
        msg = "Requested basis not available."

    z = _safe_float(z); m = _safe_float(m)

    # 2) if bad, try season
    if not (np.isfinite(z) and np.isfinite(m) and (z + m) > 0):
        try:
            z2, m2, u2, m2s = pick_basis_row(crow_dict, "season")
            z, m, used, msg = _safe_float(z2), _safe_float(m2), f"{basis_choice}→season", "Week basis missing; using season mix."
        except Exception:
            z = m = np.nan

    # 3) normalize or final fallback
    if np.isfinite(z) and np.isfinite(m) and (z + m) > 0:
        total = z + m
        z, m = z/total, m/total
        return z, m, used, msg

    z, m = 0.5, 0.5
    used = f"{basis_choice}→fallback"
    msg = "Coverage % missing in CSV; using 50/50 zone/man."
    return z, m, used, msg

# -------------------------------------------------------------------------
# projections upload helper (optional)
# -------------------------------------------------------------------------
SAMPLE_PROJ = """player,team,position,projection
Mike Evans,TB,WR,16.8
Chris Godwin,TB,WR,13.4
Rachaad White,TB,RB,15.7
Baker Mayfield,TB,QB,17.9
Nico Collins,HOU,WR,17.2
Joe Mixon,HOU,RB,15.1
C.J. Stroud,HOU,QB,21.4
"""

def load_projections(upload) -> pd.DataFrame:
    df = pd.read_csv(upload) if upload is not None else pd.read_csv(io.StringIO(SAMPLE_PROJ))
    need = {"player","team","position","projection"}
    if not need.issubset({c.lower() for c in df.columns}):
        return pd.DataFrame()
    cmap = {c.lower(): c for c in df.columns}
    df = df.rename(columns={
        cmap["player"]:"player", cmap["team"]:"team", cmap["position"]:"position", cmap["projection"]:"projection"
    })
    df["projection"] = pd.to_numeric(df["projection"], errors="coerce").fillna(0.0)
    df["team_key"] = df["team"].str.upper()
    df["pos_key"]  = df["position"].str.upper().str.strip()
    df["player"]   = df["player"].astype(str)
    return df[["player","team_key","pos_key","projection"]]

# -------------------------------------------------------------------------
# UI: global controls
# -------------------------------------------------------------------------
st.sidebar.header("Global")
days = st.sidebar.slider("Days ahead", 0, 14, 7, 1)
view = st.sidebar.radio("View", ["Matchups (traits)", "Projections"], index=0)

# shared coverage/run settings
basis = st.sidebar.selectbox("Coverage Basis", ["auto","week2","week1","season"], index=0, help="If week data missing, app falls back to season → 50/50.")
runyear = st.sidebar.radio("Run Defense Year (for QB/RB rushing context)", [2025, 2024], index=0)

# projections-only settings
if view == "Projections":
    st.sidebar.markdown("— **Projections** —")
    proj_file = st.sidebar.file_uploader("Upload projections.csv (player, team, position, projection)", type=["csv"])
    top_n = st.sidebar.slider("Top players to show", 3, 20, 10)
    cov_weight = st.sidebar.slider("Coverage weight (WR/TE/QB scale)", 0.0, 0.8, 0.30, 0.05)
    run_weight = st.sidebar.slider("Run-D weight (RB, small effect on QB)", 0.0, 0.8, 0.35, 0.05)

st.title("🏈 PlayerProp — Upcoming Games")

# fetch games
with st.spinner("Fetching upcoming games…"):
    games = get_upcoming_games(days_ahead=days)
if games.empty:
    st.error("No upcoming games in window.")
    st.stop()

st.dataframe(games[["Label","Status"]], use_container_width=True, hide_index=True)
choice = st.selectbox("Select a game", games["Label"].tolist(), index=0)
g = games.loc[games["Label"] == choice].iloc[0]
away, home = g["Away Key"], g["Home Key"]
st.caption(f"Selected: {g['Away']} ({away}) @ {g['Home']} ({home}) — {g['Kickoff']}")

# -------------------------------------------------------------------------
# shared: compute coverage mix safely for each defense (used by both views)
# -------------------------------------------------------------------------
def coverage_mix_for(def_code: str):
    crow = cov.loc[cov["def_team"] == def_code.upper()]
    if crow.empty:
        return 0.5, 0.5, "missing", "No coverage row; using 50/50."
    return safe_pick_basis(crow.iloc[0].to_dict(), basis)

# -------------------------------------------------------------------------
# VIEW 1: Matchups (traits) — ranks WR/TE/RB + shows QB fit and rushing outlook
# -------------------------------------------------------------------------
def render_matchup(off_code: str, def_code: str, title: str):
    # coverage mix
    z, m, used, msg = coverage_mix_for(def_code)

    st.markdown(f"### {title}")
    try:
        st.caption(f"Coverage basis: **{used}** → zone **{z*100:.1f}%** / man **{m*100:.1f}%**. {msg}")
    except Exception:
        st.caption(f"Coverage basis: **{used}**. {msg}")

    colA, colB = st.columns([1,2])
    with colA:
        if np.isfinite(z) and np.isfinite(m) and (z + m) > 0:
            fig, ax = plt.subplots()
            ax.pie([z, m], labels=["Zone","Man"], autopct="%1.1f%%", startangle=90)
            ax.set_title(f"{def_code} Coverage Mix")
            st.pyplot(fig, use_container_width=True)
        else:
            st.warning("Coverage mix unavailable; using 50/50 and skipping pie.")

    # WR/TE/RB from roster traits
    skill = ros[(ros["off_team"] == off_code.upper()) & (ros["pos"].isin(["WR","TE","RB"]))].copy()
    if skill.empty:
        st.warning(f"No WR/TE/RB rows for offense '{off_code}'.")
        return

    skill["tags"] = skill["tags"].fillna("").astype(str)
    skill["tag_list"] = skill["tags"].apply(lambda s: [t.strip() for t in s.split(",") if t.strip()])
    skill["fit_score"] = skill["tag_list"].apply(lambda L: score_tags_vs_coverage(L, z, m))

    # show top fits
    top_tbl = skill[["player","pos","tags","fit_score"]].sort_values("fit_score", ascending=False)
    with colB:
        st.subheader(f"Top WR/TE/RB fits — {off_code} vs {def_code}")
        st.dataframe(top_tbl, use_container_width=True, hide_index=True)

        # bar chart of best 12
        chart_df = top_tbl.head(12)
        fig2, ax2 = plt.subplots()
        ax2.barh(chart_df["player"], chart_df["fit_score"])
        ax2.invert_yaxis()
        ax2.set_xlabel("Coverage Fit Score (0–1, higher = better vs mix)")
        ax2.set_title("Player Fit Scores")
        st.pyplot(fig2, use_container_width=True)

    # QB passing fit
    qrows = qb_df[qb_df["qb_team"] == off_code.upper()].copy()
    if not qrows.empty:
        qrows["tags"] = qrows["tags"].fillna("").astype(str)
        qrows["tag_list"] = qrows["tags"].apply(lambda s: [t.strip() for t in s.split(",") if t.strip()])
        qrows["pass_fit"] = qrows["tag_list"].apply(lambda L: score_tags_vs_coverage(L, z, m))
        st.subheader(f"QB Passing Fit — {off_code} vs {def_code}")
        st.dataframe(qrows[["player","tags","pass_fit"]].sort_values("pass_fit", ascending=False),
                     use_container_width=True, hide_index=True)

    # Rushing outlook (QB/RB context)
    comp, summary, td_pct = rushing_outlook(def_code.upper(), run_df, runyear)
    if comp is None:
        st.info(f"Rushing outlook: {summary}")
    else:
        st.subheader(f"Rushing Outlook vs {def_code} — {runyear}")
        st.caption(summary)
        st.info(f"Overall rushing ease: **{comp:.0f}th percentile** (higher = easier)  |  TD-upside: **{td_pct:.0f}th**")

        # Component bars (EPA/SR/YPC/YdsG/TDs)
        y = str(runyear)
        cols = {
            "EPA/rush allowed": f"epa_per_rush_allowed_{y}",
            "Success Rate allowed": f"rush_success_rate_allowed_{y}",
            "YPC allowed": f"rush_ypc_allowed_{y}",
            "Rush Yds/G allowed": f"rush_yds_allowed_per_game_{y}",
            "TDs/G allowed": f"rush_tds_allowed_per_game_{y}",
        }
        row = run_df.loc[run_df["def_team"] == def_code.upper()]
        if not row.empty:
            idx = row.index[0]
            def pct(series):  # league percentile (higher = easier)
                s = series.dropna().astype(float)
                if s.empty: return np.nan
                ranks = s.rank(pct=True)*100.0
                return float(ranks.get(idx, np.nan))
            metrics = {label: pct(run_df[col]) for label, col in cols.items() if col in run_df.columns}
            metrics = {k:v for k,v in metrics.items() if np.isfinite(v)}
            if metrics:
                fig3, ax3 = plt.subplots()
                ax3.bar(list(metrics.keys()), list(metrics.values()))
                ax3.set_ylim(0, 100)
                ax3.set_ylabel("Percentile (higher = easier for offense)")
                ax3.set_title("Run-Defense Ease — Component Percentiles")
                plt.xticks(rotation=20, ha="right")
                st.pyplot(fig3, use_container_width=True)

# -------------------------------------------------------------------------
# VIEW 2: Projections — upload base projections and adjust using coverage/rushing from this matchup
# -------------------------------------------------------------------------
def render_projections(off_code: str, def_code: str, title: str, proj_df: pd.DataFrame, top_n: int, cov_w: float, run_w: float):
    st.markdown(f"### {title}")

    # get opponent coverage mix
    z, m, used, msg = coverage_mix_for(def_code)
    try:
        st.caption(f"Coverage basis: **{used}** → zone **{z*100:.1f}%** / man **{m*100:.1f}%**. {msg}")
    except Exception:
        st.caption(f"Coverage basis: **{used}**. {msg}")

    # rushing percentile vs this defense
    comp, summary, td_pct = rushing_outlook(def_code.upper(), run_df, runyear)

    # slice projections for this offense only (keep real names)
    base = proj_df[proj_df["team_key"] == off_code.upper()].copy()
    if base.empty:
        st.warning(f"No projections found for {off_code}. Upload projections.csv with that team.")
        return

    # try to join roster tags if available (to compute coverage fit for WR/TE/RB and even RB receiving)
    roster = ros[ros["off_team"] == off_code.upper()][["player","pos","tags"]].copy()
    if not roster.empty:
        roster["pos"] = roster["pos"].str.upper()
        roster["tags"] = roster["tags"].fillna("").astype(str)
        base = base.merge(roster.rename(columns={"pos":"pos_from_roster"}), on="player", how="left")
        # prefer typed position from projections, but keep roster one if projection missing
        base["pos_final"] = base["pos_key"].where(base["pos_key"].notna() & (base["pos_key"]!=""), base["pos_from_roster"])
        base["pos_final"] = base["pos_final"].fillna(base["pos_key"]).str.upper()
        base["tags"] = base["tags"].fillna("")
    else:
        base["pos_final"] = base["pos_key"]
        base["tags"] = ""

    # coverage fit factor from tags (0..1) → convert to multiplier ~[0.85, 1.15]
    def fit_multiplier(tag_str: str):
        tags = [t.strip() for t in str(tag_str).split(",") if t.strip()]
        if not tags:
            return 1.00
        fit = score_tags_vs_coverage(tags, z, m)  # 0..1
        # center 1.00 at fit=0.5;  +/- 0.15 range scaled by cov_w
        return 1.0 + cov_w * (fit - 0.5) * 0.3 * 2  # → approx 0.85..1.15 when cov_w=0.3

    # rushing multiplier from percentile (QB small, RB larger)
    def rush_multiplier(pos_final: str):
        if comp is None:  # no data
            return 1.0
        # map 0..100 percentile to approx 0.90..1.10 for RB; 0.95..1.05 for QB
        if str(pos_final).upper() == "RB":
            return 1.0 + run_w * ((comp - 50.0)/50.0) * 0.10  # +/- 10% scaled by run_w
        if str(pos_final).upper() == "QB":
            return 1.0 + run_w * ((comp - 50.0)/50.0) * 0.05  # +/- 5% scaled
        return 1.0

    base["fit_mult"]  = base["tags"].apply(fit_multiplier)
    base["rush_mult"] = base["pos_final"].apply(rush_multiplier)

    # final adjusted projection
    base["Adj"] = base["projection"] * base["fit_mult"] * base["rush_mult"]
    out = base[["player","team_key","pos_final","projection","Adj","tags"]].rename(
        columns={"team_key":"Team","pos_final":"Pos","projection":"Base"}
    ).sort_values("Adj", ascending=False)

    st.subheader("Defense-Aware Projections (this matchup)")
    st.dataframe(out.head(top_n), use_container_width=True, hide_index=True)

    # bar chart
    chart = out.head(min(top_n, 12))
    fig, ax = plt.subplots()
    ax.barh(chart["player"], chart["Adj"])
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted Projection")
    ax.set_title("Top Adjusted Projections")
    st.pyplot(fig, use_container_width=True)

    # team totals for quick edge
    sums = out.groupby("Team")["Adj"].sum().to_dict()
    edge = None
    if len(sums) == 1:
        st.caption(f"{list(sums.keys())[0]} total Adj: {list(sums.values())[0]:.1f}")
    elif len(sums) >= 2:
        t1, t2 = list(sums.keys())[:2]
        if abs(sums[t1]-sums[t2]) < 1e-6:
            edge = "Even"
        elif sums[t1] > sums[t2]:
            edge = f"{t1} edge (+{sums[t1]-sums[t2]:.1f})"
        else:
            edge = f"{t2} edge (+{sums[t2]-sums[t1]:.1f})"
        st.caption(f"Team adjusted totals — {t1}: {sums[t1]:.1f}, {t2}: {sums[t2]:.1f} → {edge}")

# -------------------------------------------------------------------------
# RENDER
# -------------------------------------------------------------------------
tab1, tab2 = st.tabs([f"{away} offense @ {home} defense — Matchups", f"{away}/{home} — Projections"])

with tab1:
    # both directions in stacked sections so you can see each offense vs the other's defense
    render_matchup(away, home, f"{away} offense vs {home} defense")
    st.divider()
    render_matchup(home, away, f"{home} offense vs {away} defense")

with tab2:
    # projections view lets you pick which offense to adjust (away or home)
    st.subheader("Choose offense to project")
    side = st.radio("Offense", [f"{away} (away)", f"{home} (home)"], index=0, horizontal=True)
    proj_team = away if side.startswith(away) else home
    opp_team  = home if proj_team == away else away

    # load or sample projections
    if view == "Projections":
        proj_df = load_projections(st.session_state.get("proj_file_forced", None)) if "proj_file_forced" in st.session_state else load_projections(None)
        # if the user uploaded in sidebar, override
        _upload = st.sidebar.file_uploader if False else None  # placeholder to satisfy linter
    else:
        proj_df = load_projections(None)

    # if user actually uploaded projections in sidebar
    if "proj_file_obj" not in st.session_state:
        st.session_state["proj_file_obj"] = None
    uploaded = st.sidebar.file_uploader("Upload projections.csv (player, team, position, projection)", type=["csv"], key="proj_up")
    if uploaded is not None:
        proj_df = load_projections(uploaded)
        st.session_state["proj_file_obj"] = uploaded

    if proj_df.empty:
        st.info("No projections loaded. Upload a projections CSV in the sidebar (player, team, position, projection). "
                "Using a tiny sample so you can see the UI.")
        proj_df = load_projections(None)

    # use the same sliders from the sidebar if we’re in Projections view; else set defaults
    top_n  = st.sidebar.slider("Top players to show", 3, 20, 10, key="top_n_proj") if view == "Projections" else 10
    cov_w  = st.sidebar.slider("Coverage weight (WR/TE/QB)", 0.0, 0.8, 0.30, 0.05, key="cov_w_proj") if view == "Projections" else 0.30
    run_w  = st.sidebar.slider("Run-D weight (RB/QB small)", 0.0, 0.8, 0.35, 0.05, key="run_w_proj") if view == "Projections" else 0.35

    render_projections(proj_team, opp_team, f"{proj_team} offense vs {opp_team} defense", proj_df, top_n, cov_w, run_w)

st.markdown("---")
st.caption("Notes: The Matchups tab uses your roster tags and coverage tendencies to rank WR/TE/RB fits and show QB/RB rushing context. "
           "The Projections tab adjusts uploaded base projections using the same opponent coverage mix and rushing ease for the selected game. "
           "If week coverage is missing, the app falls back to season or 50/50.")
