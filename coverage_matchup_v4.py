#!/usr/bin/env python3
"""
coverage_matchup_v4.py

New in v4:
- Uses run-defense TDs allowed (per game) to compute a TD-upside percentile.
- Lets you choose run-defense YEAR: 2024 (baseline) or 2025 (in-progress) with --runyear.
- Prints both: overall rushing ease + separate TD-upside readout.

Examples:
  # Team ranking (WR/TE/RB vs coverage; runyear doesn't matter here)
  python coverage_matchup_v4.py --off MIN --def LV --basis auto --top 8

  # QB, include rushing outlook (uses run-defense metrics for chosen year)
  python coverage_matchup_v4.py --off PHI --def LV --basis auto --player "Jalen Hurts" --role QB --runyear 2025

  # RB, 2024 baseline
  python coverage_matchup_v4.py --off ATL --def MIN --basis auto --player "Bijan Robinson" --role RB --runyear 2024

Required files (same folder):
  - coverage_tendencies_MASTER.csv
  - rosters_with_traits.csv
  - run_defense_metrics_2024_2025_FINAL.csv
Optional:
  - qb_traits.csv  (columns: qb_team, player, tags)  e.g., tags: scrambler,zone_reader,man_beater
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

TRAIT_WEIGHTS = {
    "zone_finder": {"zone": 1.00, "man": 0.25},
    "seam_threat": {"zone": 0.85, "man": 0.35},
    "yac":         {"zone": 0.65, "man": 0.50},
    "press_beater":{"zone": 0.25, "man": 1.00},
    "burner":      {"zone": 0.30, "man": 0.85},
    "contested":   {"zone": 0.55, "man": 0.55},
    # Optional QB tags if qb_traits.csv present:
    "zone_reader": {"zone": 0.90, "man": 0.40},
    "man_beater":  {"zone": 0.35, "man": 0.95},
    "scrambler":   {"zone": 0.40, "man": 0.60},  # coverage fit only; rushing handled separately
}

def score_tags_vs_coverage(tags, zone, man):
    total = 0.0
    tags = [t.strip() for t in tags if t.strip()]
    for t in tags:
        w = TRAIT_WEIGHTS.get(t, {"zone":0.0, "man":0.0})
        total += w["zone"]*zone + w["man"]*man
    return total / max(1, len(tags))

def pick_basis_row(row, basis):
    """Return (zone, man, basis_used, details)"""
    def f(x):
        try: return float(x)
        except: return None
    w2z,w2m = f(row.get("week2_zone_pct")), f(row.get("week2_man_pct"))
    w1z,w1m = f(row.get("week1_zone_pct")), f(row.get("week1_man_pct"))
    sz,sm   = f(row.get("season2024_zone_pct")), f(row.get("season2024_man_pct"))
    if basis == "week2":
        if w2z is None or w2m is None: raise ValueError("Week 2 basis requested but missing for this team.")
        return w2z,w2m,"week2","Using Week 2 coverage mix."
    if basis == "week1":
        if w1z is None or w1m is None: raise ValueError("Week 1 basis requested but missing for this team.")
        return w1z,w1m,"week1","Using Week 1 coverage mix."
    if basis == "season":
        if sz is None or sm is None: raise ValueError("Season 2024 basis requested but missing for this team.")
        return sz,sm,"season","Using 2024 season coverage mix."
    # auto
    if w2z is not None and w2m is not None: return w2z,w2m,"week2","Auto-picked Week 2 (freshest)."
    if w1z is not None and w1m is not None: return w1z,w1m,"week1","Auto-picked Week 1 (fallback)."
    if sz is not None and sm is not None:   return sz,sm,"season","Auto-picked 2024 season (baseline)."
    raise ValueError("No coverage data available for this defense.")

def basis_deltas(row):
    values = []
    for label, zcol, mcol in [("W2","week2_zone_pct","week2_man_pct"),
                              ("W1","week1_zone_pct","week1_man_pct"),
                              ("SZN24","season2024_zone_pct","season2024_man_pct")]:
        z = row.get(zcol); m = row.get(mcol)
        try:
            z = None if z is None else float(z)
            m = None if m is None else float(m)
        except: z,m=None,None
        if z is not None and m is not None: values.append((label,z,m))
    if len(values) <= 1: return None
    base = values[0]
    lines = ["Coverage mix deltas (relative to {}):".format(base[0])]
    for label,z,m in values[1:]:
        dz = (z-base[1])*100; dm=(m-base[2])*100
        lines.append(f"  {label}: zone {dz:+.1f} pp, man {dm:+.1f} pp")
    return "\n".join(lines)

def percentile_rank(series, higher_is_easier=True):
    """Return percentile ranks (0-100). If higher_is_easier=False, invert."""
    s = series.dropna().astype(float)
    if s.empty:
        return pd.Series(index=series.index, dtype=float)
    ranks = s.rank(pct=True) * 100.0
    if not higher_is_easier:
        ranks = 100.0 - ranks
    return ranks.reindex(series.index)

def rushing_outlook(def_team, run_df, runyear):
    """Compute composite rushing 'ease' + TD-upside percentiles.
       runyear: 2024 or 2025
    """
    # Select columns by year
    y = str(runyear)
    cols = {
        "epa": f"epa_per_rush_allowed_{y}",
        "sr":  f"rush_success_rate_allowed_{y}",
        "ypc": f"rush_ypc_allowed_{y}",
        "ydg": f"rush_yds_allowed_per_game_{y}",
        "tds": f"rush_tds_allowed_per_game_{y}",
    }
    for c in cols.values():
        if c not in run_df.columns:
            return None, f"Run-defense column '{c}' missing. Update your CSV.", None

    row = run_df.loc[run_df["def_team"].str.upper()==def_team.upper()]
    if row.empty:
        return None, "No run-defense row for team.", None

    # League percentiles (higher is easier for offense)
    ep = percentile_rank(run_df[cols["epa"]], higher_is_easier=True)
    sr = percentile_rank(run_df[cols["sr"]],  higher_is_easier=True)
    ypc = percentile_rank(run_df[cols["ypc"]], higher_is_easier=True)
    ydg = percentile_rank(run_df[cols["ydg"]], higher_is_easier=True)
    tds = percentile_rank(run_df[cols["tds"]], higher_is_easier=True)

    idx = row.index[0]
    # Composite "moving the ball on the ground" ease
    ease_parts = []
    ease_weights = []
    ease_labels = []
    for label, series, w in [
        ("EPA/rush allowed", ep, 0.40),
        ("Success Rate allowed", sr, 0.30),
        ("YPC allowed", ypc, 0.20),
        ("Rush Yds/G allowed", ydg, 0.10),
    ]:
        val = series.get(idx, np.nan)
        if not np.isnan(val):
            ease_parts.append(val); ease_weights.append(w); ease_labels.append((label, float(val)))
    ease_pct = float(np.average(ease_parts, weights=ease_weights)) if ease_parts else np.nan

    # Separate TD-upside percentile (not diluted into 'ease')
    td_val = tds.get(idx, np.nan)
    td_pct = float(td_val) if not np.isnan(td_val) else np.nan

    ease_text = " | ".join(f"{lab}: {val:.0f}th pct" for lab,val in ease_labels) if ease_labels else "—"
    return ease_pct, ease_text, td_pct

def load_qb_traits(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    for col in ["qb_team","player","tags"]:
        if col not in df.columns:
            return None
    return df

def main():
    ap = argparse.ArgumentParser(description="Coverage + Run Defense matchup engine (players and team).")
    ap.add_argument("--off", required=True, help="Offense team code (e.g., MIN)")
    ap.add_argument("--def", dest="defn", required=True, help="Defense team code (e.g., ATL)")
    ap.add_argument("--basis", choices=["auto","week2","week1","season"], default="auto",
                    help="Coverage dataset to use. Default: auto (W2->W1->Season).")
    ap.add_argument("--runyear", choices=[2024, 2025], type=int, default=2025,
                    help="Which season's run-defense metrics to use. Default 2025 (in-progress).")
    ap.add_argument("--top", type=int, default=8, help="How many rows when listing team rankings.")
    ap.add_argument("--player", help="Specific player name for individual outlook.")
    ap.add_argument("--role", choices=["QB","RB","WR","TE"], help="Role of the player.")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    cov_path = os.path.join(here, "coverage_tendencies_MASTER.csv")
    ros_path = os.path.join(here, "rosters_with_traits.csv")
    run_path = os.path.join(here, "run_defense_metrics_2024_2025_FINAL.csv")
    qb_path  = os.path.join(here, "qb_traits.csv")

    # Load data
    if not os.path.exists(cov_path): print(f"ERROR: Missing {cov_path}", file=sys.stderr); sys.exit(1)
    if not os.path.exists(ros_path): print(f"ERROR: Missing {ros_path}", file=sys.stderr); sys.exit(1)
    if not os.path.exists(run_path): print(f"ERROR: Missing {run_path}", file=sys.stderr); sys.exit(1)
    cov = pd.read_csv(cov_path)
    ros = pd.read_csv(ros_path)
    run_df = pd.read_csv(run_path)
    qb_df = load_qb_traits(qb_path)

    # Coverage basis
    crow_df = cov.loc[cov["def_team"].str.upper()==args.defn.upper()]
    if crow_df.empty: print(f"ERROR: No coverage row for defense '{args.defn}'.", file=sys.stderr); sys.exit(2)
    crow = crow_df.iloc[0].to_dict()
    try:
        zone, man, basis_used, basis_msg = pick_basis_row(crow, args.basis)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr); sys.exit(3)

    print(f"\n=== Matchup: {args.off.upper()} offense vs {args.defn.upper()} defense ===")
    print(f"Coverage basis: {basis_used}  |  Mix: zone {zone*100:.1f}% / man {man*100:.1f}%")
    print(basis_msg)
    delta_text = basis_deltas(crow)
    if delta_text: print(delta_text)

    # If a specific player is requested
    if args.player and args.role:
        role = args.role.upper()
        name = args.player.strip()

        # Receiving vs coverage (WR/TE/RB from roster file; QB from qb_traits if present)
        tags = []
        if role in ("WR","TE","RB"):
            prow = ros[(ros["off_team"].str.upper()==args.off.upper()) & (ros["player"].str.lower()==name.lower())]
            if prow.empty:
                # Fall back to any player with same name (across teams)
                prow = ros[ros["player"].str.lower()==name.lower()]
            if prow.empty:
                print(f"\n[Receiving] No roster tags for {name}. Add to rosters_with_traits.csv.", file=sys.stderr)
            else:
                tags = [t.strip() for t in str(prow.iloc[0]["tags"]).split(",") if t.strip()]
                rec_fit = score_tags_vs_coverage(tags, zone, man)
                print(f"\n[Receiving vs coverage] {name} ({role})  Score: {rec_fit:.3f}  Tags: {', '.join(tags)}")
        elif role == "QB":
            if qb_df is not None:
                qrow = qb_df[(qb_df["qb_team"].str.upper()==args.off.upper()) & (qb_df["player"].str.lower()==name.lower())]
                if qrow.empty:
                    qrow = qb_df[qb_df["player"].str.lower()==name.lower()]
                if not qrow.empty:
                    tags = [t.strip() for t in str(qrow.iloc[0]["tags"]).split(",") if t.strip()]
                    pass_fit = score_tags_vs_coverage(tags, zone, man)
                    print(f"\n[Passing vs coverage] {name} (QB)  Score: {pass_fit:.3f}  Tags: {', '.join(tags)}")
                else:
                    print(f"\n[Passing vs coverage] No QB traits for {name}. Add to qb_traits.csv.", file=sys.stderr)
            else:
                print(f"\n[Passing vs coverage] No qb_traits.csv found; skipping QB coverage fit.", file=sys.stderr)

        # Rushing outlook for RB and QB (uses chosen runyear)
        if role in ("RB","QB"):
            comp, summary, td_pct = rushing_outlook(args.defn.upper(), run_df, args.runyear)
            if comp is None:
                print(f"\n[Rushing outlook] {summary}", file=sys.stderr)
            else:
                print(f"\n[Rushing outlook vs run defense, {args.runyear}] Overall ease: {comp:.0f}th percentile (higher is easier)")
                print(f"  Components → {summary}")
                if td_pct is not None and not np.isnan(td_pct):
                    print(f"  TD-upside percentile: {td_pct:.0f}th (scoring likelihood proxy)")
                else:
                    print(f"  TD-upside percentile: — (fill rush_tds_allowed_per_game_{args.runyear})")
        return

    # Otherwise, do the team-level ranking (WR/TE/RB) by coverage only
    pool = ros.loc[ros["off_team"].str.upper()==args.off.upper()].copy()
    if pool.empty:
        print(f"ERROR: No roster found for offense '{args.off}' in rosters_with_traits.csv", file=sys.stderr)
        sys.exit(4)
    pool["tag_list"] = pool["tags"].fillna("").apply(lambda s: [x.strip() for x in str(s).split(",") if x.strip()])
    pool["fit_score"] = pool["tag_list"].apply(lambda L: score_tags_vs_coverage(L, zone, man))

    out = pool[["player","pos","tags","fit_score"]].sort_values("fit_score", ascending=False).head(args.top)
    print("\n{:<22} {:<4} {:<9} {}".format("Player","Pos","Score","Tags"))
    print("-"*78)
    for _, r in out.iterrows():
        print("{:<22} {:<4} {:<9.3f} {}".format(r["player"], r["pos"], r["fit_score"], r["tags"]))


if __name__ == "__main__":
    main()
