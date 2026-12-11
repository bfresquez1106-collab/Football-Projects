"""One-page match report from StatsBomb or Impect open data.

Usage:
    from match_report import match_report
    match_report(18235, "Inter Milan", "Bayern Munich",
                 subtitle="Champions League final, 22 May 2010")

    # Impect (Bundesliga 2023/24); team names as in impect_matches()
    match_report(122839, "Bayer 04 Leverkusen", "RasenBallsport Leipzig",
                 source="impect", data_dir="open-data/data",
                 labels={"Bayer 04 Leverkusen": "Leverkusen",
                         "RasenBallsport Leipzig": "RB Leipzig"})

Page layout, in three columns:
    left   - score, stats table, shot map
    middle - left team's six maps
    right  - right team's six maps
Team maps are drawn on vertical pitches, attacking upward.

Needs xt16.npy (the xT grid) in the same folder as this file.
Team names must match the data exactly (e.g. "Manchester United").
"""
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mplsoccer import Pitch, VerticalPitch
from statsbombpy import sb
from impect_events import impect_events, impect_short_names

warnings.filterwarnings("ignore")

# colors
BLUE = "#2F5DA8"       # left team
RED = "#D2382D"        # right team
BACKGROUND = "#FAFAF7"
BLACK = "#1C1C1C"
GRAY = "#6B6B6B"       # secondary text
LIGHT_GRAY = "#B5B5AE" # missed passes
LINES = "#CDCDC6"      # pitch lines

plt.rcParams["font.family"] = ["PT Sans", "DejaVu Sans"]

# a light outline behind labels so they stay readable over lines and dots
HALO = [pe.withStroke(linewidth=5, foreground=BACKGROUND)]

# label fixes that nicknames in the lineups do not cover
KNOWN_NAMES = {
    "Esteban Matías Cambiasso Delau": "Cambiasso",
    "Júlio César Soares de Espíndola": "Júlio César",
    "Lucimar da Silva Ferreira": "Lúcio",
    "Samuel Eto''o Fils": "Eto'o",
    "Walter Adrián Samuel Luján": "Samuel",
    "Mario Gómez García": "Gómez",
    "Daniel Van Buyten": "Van Buyten",
    "Mark van Bommel": "Van Bommel",
    "Maicon Douglas Sisenando": "Maicon",
}

XT16 = np.load(Path(__file__).parent / "xt16.npy")   # the xT grid, 12 rows x 16 cols


# ----------------------------------------------------------- helpers

def draw_pitch(ax, vertical=True):
    """Draw an empty pitch on ax. Vertical pitches attack upward.

    mplsoccer converts the x, y we give pitch.scatter / lines / arrows,
    so the same StatsBomb coordinates work on both kinds of pitch.
    """
    kind = VerticalPitch if vertical else Pitch
    pitch = kind(pitch_type="statsbomb", pitch_color=BACKGROUND,
                 line_color=LINES, linewidth=0.9)
    pitch.draw(ax=ax)
    return pitch


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=15, color=GRAY, pad=10)


def xy(df, column="location"):
    """Split a column of [x, y] lists into two columns of numbers."""
    return df[column].apply(lambda loc: loc[0]), df[column].apply(lambda loc: loc[1])


# ---------------------------------------------------------------- xT

def zone_xt(x, y):
    """xT value of the zone each (x, y) is in."""
    col = np.clip((np.asarray(x) / 120 * 16).astype(int), 0, 15)
    row = np.clip((np.asarray(y) / 80 * 12).astype(int), 0, 11)
    return XT16.ravel()[row * 16 + col]


def xt_moves(events, team):
    # completed passes (no outcome) plus all carries
    m = events[(events["team"] == team) & events["type"].isin(["Pass", "Carry"])].copy()
    m = m[m["pass_outcome"].isna()]
    m["end"] = m["pass_end_location"].combine_first(m["carry_end_location"])
    m = m.dropna(subset=["location", "end"])

    m["x"], m["y"] = xy(m)
    end_x, end_y = xy(m, "end")

    # value of where it ended minus value of where it started
    m["xt"] = zone_xt(end_x, end_y) - zone_xt(m["x"], m["y"])

    # progressive moves only, as in Soccermatics
    return m[m["xt"] > 0]


def xt_map(ax, events, team, color, vmax):
    m = xt_moves(events, team)
    pitch = draw_pitch(ax)

    stat = pitch.bin_statistic(m["x"], m["y"], values=m["xt"], statistic="sum", bins=(8, 6))
    ramp = LinearSegmentedColormap.from_list("ramp", [BACKGROUND, color])
    pitch.heatmap(stat, ax=ax, cmap=ramp, edgecolors=BACKGROUND, linewidth=0.8,
                  vmin=0, vmax=vmax, zorder=1)

    # write the value in each zone worth 0.08 or more
    stat["statistic"] = np.where(stat["statistic"] >= 0.08, stat["statistic"], 0)
    for label in pitch.label_heatmap(stat, ax=ax, str_format="{:.2f}", exclude_zeros=True,
                                     ha="center", va="center", fontsize=14, zorder=3):
        dark_cell = float(label.get_text()) / vmax > 0.55
        label.set_color(BACKGROUND if dark_cell else BLACK)

    title(ax, f"xT added by start zone  ·  total {m['xt'].sum():.2f}")


# ------------------------------------------------------- pass maps

PASS_MAPS = {
    "in_final_third":   ("Passes in final third",
                         lambda p: p["x"] >= 80),
    "into_final_third": ("Passes into final third",
                         lambda p: (p["x"] < 80) & (p["end_x"] >= 80)),
    "to_box":           ("Passes to the box",
                         lambda p: (p["end_x"] >= 102) & p["end_y"].between(18, 62)),
}


def pass_map(ax, events, team, color, which):
    name, keep = PASS_MAPS[which]

    p = events[(events["team"] == team) & (events["type"] == "Pass")]
    p = p.dropna(subset=["pass_end_location"]).copy()
    p["x"], p["y"] = xy(p)
    p["end_x"], p["end_y"] = xy(p, "pass_end_location")
    p = p[keep(p)]
    done = p["pass_outcome"].isna()
    hit, miss = p[done], p[~done]

    pitch = draw_pitch(ax)

    # missed passes: thin gray arrows underneath
    pitch.arrows(miss["x"], miss["y"], miss["end_x"], miss["end_y"], color=LIGHT_GRAY,
                 alpha=0.8, width=0.8, headwidth=3, headlength=3, zorder=1, ax=ax)

    # completed passes in the team color; the longer the pass, the heavier the line
    length = np.hypot(hit["end_x"] - hit["x"], hit["end_y"] - hit["y"])
    short, mid = length.quantile([1 / 3, 2 / 3]) if len(hit) >= 3 else (0, 0)
    for lo, hi, width, alpha in [(-1, short, 0.9, 0.6), (short, mid, 1.4, 0.75),
                                 (mid, 1e9, 2.1, 0.9)]:
        g = hit[(length > lo) & (length <= hi)]
        pitch.arrows(g["x"], g["y"], g["end_x"], g["end_y"], color=color, alpha=alpha,
                     width=width, headwidth=4, headlength=4, zorder=2, ax=ax)

    title(ax, f"{name}  ·  {done.sum()}/{len(p)} ({done.mean() * 100:.0f}%)")


# ------------------------------------------------------- pass network

def pass_network(ax, events, team, color, short_names, min_passes=5, max_links=14):
    p = events[(events["team"] == team) & (events["type"] == "Pass")].copy()
    p = p[p["pass_outcome"].isna()].dropna(subset=["pass_recipient"])
    p["x"], p["y"] = xy(p)

    # each player's average position and number of passes
    avg = p.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), n=("type", "count"))

    subs = events[(events["team"] == team) & (events["type"] == "Substitution")]
    came_on = set(subs["substitution_replacement"].dropna())

    pairs = p.groupby(["player", "pass_recipient"]).size().reset_index(name="count")
    pairs = pairs[pairs["count"] >= min_passes].nlargest(max_links, "count")

    pitch = draw_pitch(ax)
    title(ax, f"Pass network  ·  {min_passes}+ passes")

    for _, row in pairs.iterrows():
        a, b = row["player"], row["pass_recipient"]
        if a in avg.index and b in avg.index:
            pitch.lines(avg.loc[a, "x"], avg.loc[a, "y"], avg.loc[b, "x"], avg.loc[b, "y"],
                        lw=0.8 + row["count"] / pairs["count"].max() * 6,
                        color=color, alpha=0.5, zorder=1, ax=ax)

    # substitutes in light gray, starters in the team color
    colors = [LIGHT_GRAY if name in came_on else color for name in avg.index]
    pitch.scatter(avg["x"], avg["y"], s=avg["n"] * 12, c=colors, edgecolors=BACKGROUND,
                  linewidth=1.2, zorder=2, ax=ax)

    # names: try spots around the dot, nearest first, and keep the first one
    # that does not overlap a name already placed. Offsets are in screen
    # points ("offset points"), so "above" means above on any pitch.
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    spots = []
    for r in (9, 15, 22, 30, 38, 46):
        spots += [(0, r, "center", "bottom"), (0, -r, "center", "top"),
                  (r, 0, "left", "center"), (-r, 0, "right", "center"),
                  (r * 0.8, r * 0.8, "left", "bottom"), (-r * 0.8, r * 0.8, "right", "bottom"),
                  (r * 0.8, -r * 0.8, "left", "top"), (-r * 0.8, -r * 0.8, "right", "top")]
    placed = []
    for name, row in avg.sort_values("n", ascending=False).iterrows():
        label = short_names.get(name, name.split()[-1])
        for dx, dy, ha, va in spots:
            t = pitch.annotate(label, xy=(row["x"], row["y"]), xytext=(dx, dy),
                               textcoords="offset points", ha=ha, va=va, fontsize=15,
                               fontweight="bold", color=BLACK, path_effects=HALO,
                               zorder=4, ax=ax)
            box = t.get_window_extent(renderer).expanded(1.08, 1.15)
            if not any(box.overlaps(other) for other in placed):
                break
            if (dx, dy) != spots[-1][:2]:     # keep the last try if nothing fit
                t.remove()
        placed.append(box)


# ----------------------------------------------------------- shot map

def shot_map(ax, events, left, right, short_names):
    """Both teams on one horizontal pitch. Dot size = xG, filled = goal."""
    shots = events[events["type"] == "Shot"].copy()
    shots["x"], shots["y"] = xy(shots)

    pitch = draw_pitch(ax, vertical=False)

    totals = {}
    for team, color, flip in [(right, RED, False), (left, BLUE, True)]:
        s = shots[shots["team"] == team]
        x, y = s["x"], s["y"]
        if flip:                                   # left team attacks the left goal
            x, y = 120 - x, 80 - y
        goal = s["shot_outcome"] == "Goal"
        size = s["shot_statsbomb_xg"] * 2000 + 25

        pitch.scatter(x[~goal], y[~goal], s=size[~goal], facecolors="none",
                      edgecolors=color, linewidths=1.3, zorder=2, ax=ax)
        pitch.scatter(x[goal], y[goal], s=size[goal], color=color,
                      edgecolors=BLACK, linewidths=0.8, zorder=3, ax=ax)

        # scorer names next to their best chance; nudge down if two would touch
        placed = []
        for player, g in s[goal].groupby("player"):
            best = g["shot_statsbomb_xg"].idxmax()
            name = short_names.get(player, player.split()[-1])
            if len(g) > 1:
                name += f" ×{len(g)}"
            lx, ly = x[best] + 2.5, y[best] - 3
            for px, py in placed:
                if abs(lx - px) < 14 and abs(ly - py) < 4.5:
                    ly = py + 4.5
            placed.append((lx, ly))
            ax.text(lx, ly, name, fontsize=15, color=BLACK, path_effects=HALO, zorder=4)

        totals[team] = s["shot_statsbomb_xg"].sum()

    ax.set_title(f"{totals[left]:.2f} xG", loc="left", fontsize=22,
                 fontweight="bold", color=BLUE, pad=10)
    ax.set_title(f"{totals[right]:.2f} xG", loc="right", fontsize=22,
                 fontweight="bold", color=RED, pad=10)
    ax.set_title("Shot map  ·  size = xG", loc="center", fontsize=15, color=GRAY, pad=10)


# ------------------------------------------------- PPDA and stats table

def ppda(events, team, zone_x=48):
    # passes the opponent makes in their own 60% of the pitch
    opp = events[(events["type"] == "Pass") & (events["team"] != team)]
    passes_allowed = (xy(opp)[0] <= 120 - zone_x).sum()

    # our defensive actions in the pressing zone
    mine = events[events["team"] == team]
    is_tackle = (mine["type"] == "Duel") & (mine["duel_type"] == "Tackle")
    is_action = is_tackle | mine["type"].isin(["Interception", "Foul Committed"])
    acts = mine[is_action].dropna(subset=["location"])
    actions = (xy(acts)[0] >= zone_x).sum()

    return passes_allowed / actions


def stats_table(ax, events, left, right):
    passes = events[events["type"] == "Pass"].copy()
    passes["x"] = xy(passes)[0]
    n_pass = {t: (passes["team"] == t).sum() for t in (left, right)}
    n_final_third = {t: ((passes["team"] == t) & (passes["x"] >= 80)).sum() for t in (left, right)}

    columns = {}
    for t in (left, right):
        shots = events[(events["team"] == t) & (events["type"] == "Shot")]
        mine = passes[passes["team"] == t]
        fouls = ((events["team"] == t) & (events["type"] == "Foul Committed")).sum()
        columns[t] = [
            f"{len(shots)}",
            f"{shots['shot_statsbomb_xg'].sum():.2f}",
            f"{shots['shot_statsbomb_xg'].mean():.2f}",
            f"{n_pass[t] / sum(n_pass.values()) * 100:.1f}",
            f"{n_final_third[t] / sum(n_final_third.values()) * 100:.1f}",
            f"{(mine['pass_cross'] == True).sum()}",
            f"{(mine['pass_type'] == 'Corner').sum()}",
            f"{fouls}",
            f"{ppda(events, t):.1f}",
        ]
    labels = ["Shots", "xG", "xG per shot", "Possession %", "Field tilt %",
              "Crosses", "Corners", "Fouls", "PPDA"]

    # drawn by hand: a header row with a team-colored dot over each column,
    # then one row per stat with a hairline under it
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    step = 0.088                                   # height of one row
    x_left, x_right = 0.72, 1.0                    # right edges of the two columns
    y = 0.5 + (len(labels) + 1) * step / 2 - step / 2

    ax.scatter([x_left - 0.03], [y], s=420, color=BLUE, clip_on=False)
    ax.scatter([x_right - 0.03], [y], s=420, color=RED, clip_on=False)
    ax.plot([0, 1], [y - step / 2] * 2, color=BLACK, lw=1.4, clip_on=False)

    for i, label in enumerate(labels):
        y -= step
        ax.text(0, y, label, ha="left", va="center", fontsize=17, color=GRAY)
        ax.text(x_left, y, columns[left][i], ha="right", va="center", fontsize=20, color=BLACK)
        ax.text(x_right, y, columns[right][i], ha="right", va="center", fontsize=20, color=BLACK)
        ax.plot([0, 1], [y - step / 2] * 2, color=BLACK, lw=0.65, alpha=0.4, clip_on=False)


# ------------------------------------------------- defensive actions

MARKERS = {                      # kind: (marker, fill color, edge color)
    "Ball recovery": ("o", BACKGROUND, BLACK),
    "Clearance":     ("s", "#D2D2CC", GRAY),
    "Interception":  ("D", BLACK, BLACK),
    "Block":         ("v", BACKGROUND, BLACK),
    "Won tackle":    ("o", BLACK, BLACK),
    "Lost tackle":   ("X", BACKGROUND, BLACK),
}
WON = ["Won", "Success In Play", "Success Out"]
LOST = ["Lost In Play", "Lost Out"]


def defensive_actions(ax, events, team):
    d = events[events["team"] == team].dropna(subset=["location"]).copy()
    d["x"], d["y"] = xy(d)

    is_tackle = (d["type"] == "Duel") & (d["duel_type"] == "Tackle")
    d["kind"] = np.select(
        [d["type"] == "Ball Recovery",
         d["type"] == "Clearance",
         d["type"] == "Interception",
         d["type"] == "Block",
         is_tackle & d["duel_outcome"].isin(WON),
         is_tackle & d["duel_outcome"].isin(LOST)],
        ["Ball recovery", "Clearance", "Interception", "Block", "Won tackle", "Lost tackle"],
        default="other")
    d = d[d["kind"] != "other"]

    pitch = draw_pitch(ax)
    for kind, (marker, fill, edge) in MARKERS.items():
        k = d[d["kind"] == kind]
        pitch.scatter(k["x"], k["y"], marker=marker, s=55, facecolors=fill,
                      edgecolors=edge, linewidths=0.9, zorder=3, ax=ax)

    # dashed line across the pitch at the average height (clearances left out)
    avg_x = d.loc[d["kind"] != "Clearance", "x"].mean()
    pitch.lines(avg_x, 0, avg_x, 80, color=BLACK, lw=1.3, linestyle=(0, (5, 3)),
                zorder=2, ax=ax)
    pitch.annotate(f"{avg_x / 120 * 100:.1f}% up the pitch", xy=(avg_x, 80), xytext=(-4, 6),
                   textcoords="offset points", ha="right", va="bottom", fontsize=15,
                   color=BLACK, path_effects=HALO, ax=ax)

    title(ax, f"Defensive actions  ·  {len(d)}")


# --------------------------------------------------- the whole page

def goals(events, team):
    shot_goals = ((events["team"] == team) & (events["type"] == "Shot")
                  & (events["shot_outcome"] == "Goal") & (events["period"] < 5)).sum()
    own_goals = ((events["team"] == team) & (events["type"] == "Own Goal For")).sum()
    return shot_goals + own_goals


def auto_short_names(match_id):
    """Short player labels from the lineups: nickname if there is one, else surname."""
    lineups = sb.lineups(match_id=match_id)
    frames = lineups.values() if isinstance(lineups, dict) else [lineups]
    names = {}
    for df in frames:
        for _, row in df.iterrows():
            nick = row["player_nickname"]
            label = nick if isinstance(nick, str) else row["player_name"]
            names[row["player_name"]] = label.split()[-1]
    return names


def match_report(match_id, left, right, subtitle=None, save_as=None,
                 source="statsbomb", data_dir=None, labels=None, short_names=None):
    labels = labels or {}
    if source == "impect":
        events = impect_events(match_id, data_dir)
        short_names = {**impect_short_names(match_id, data_dir), **(short_names or {})}
        credit = "Data: Impect open data"
    else:
        events = sb.events(match_id=match_id)
        short_names = {**auto_short_names(match_id), **KNOWN_NAMES, **(short_names or {})}
        credit = "Data: StatsBomb open data"

    # some matches lack a column entirely (e.g. no carries): add it empty
    for c in ["pass_cross", "pass_type", "carry_end_location", "duel_type",
              "duel_outcome", "shot_type", "substitution_replacement"]:
        if c not in events.columns:
            events[c] = np.nan

    # stop early, with a clear message, if a team name is wrong
    for t in (left, right):
        if t not in set(events["team"]):
            raise ValueError(f"'{t}' not found. Teams here: "
                             f"{sorted(events['team'].dropna().unique())}")

    left_name, right_name = labels.get(left, left), labels.get(right, right)

    # one shared xT color scale for both teams, so the two maps compare fairly
    tops = []
    for t in (left, right):
        m = xt_moves(events, t)
        h, _, _ = np.histogram2d(m["x"], m["y"], bins=(8, 6),
                                 range=[[0, 120], [0, 80]], weights=m["xt"])
        tops.append(h.max())
    xt_vmax = max(0.1, round(max(tops) * 1.05, 2))

    fig = plt.figure(figsize=(27, 21), facecolor=BACKGROUND)

    # the page: three equal columns, a legend strip under them
    page = fig.add_gridspec(2, 1, height_ratios=[1, 0.05], hspace=0.03,
                            left=0.02, right=0.98, top=0.975, bottom=0.02)
    columns = page[0].subgridspec(1, 3, wspace=0.09)

    # left column: header, stats table, shot map
    left_col = columns[0].subgridspec(3, 1, height_ratios=[0.3, 1.3, 0.75], hspace=0.1)

    ax = fig.add_subplot(left_col[0])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    size = 24 if max(len(left_name), len(right_name)) <= 13 else 19
    ax.text(0.0, 0.62, left_name, ha="left", va="center", fontsize=size,
            fontweight="bold", color=BLACK)
    ax.text(1.0, 0.62, right_name, ha="right", va="center", fontsize=size,
            fontweight="bold", color=BLACK)
    ax.text(0.5, 0.62, f"{goals(events, left)}–{goals(events, right)}",
            ha="center", va="center", fontsize=54, fontweight="bold", color=BLACK)
    if subtitle:
        ax.text(0.5, 0.12, subtitle, ha="center", va="center", fontsize=18, color=GRAY)

    stats_table(fig.add_subplot(left_col[1]), events, left, right)

    ax = fig.add_subplot(left_col[2])
    shot_map(ax, events, left, right, short_names)
    ax.set_anchor("S")                         # sit on the page's bottom line

    # middle and right columns: team name, then six maps in a 2 x 3 grid
    for i, (team, name, color) in enumerate([(left, left_name, BLUE),
                                             (right, right_name, RED)]):
        grid = columns[i + 1].subgridspec(4, 2, height_ratios=[0.08, 1, 1, 1],
                                          hspace=0.17, wspace=0.12)
        ax = fig.add_subplot(grid[0, :])
        ax.axis("off")
        ax.text(0, 0.5, name, ha="left", va="center", fontsize=24,
                fontweight="bold", color=BLACK, transform=ax.transAxes)

        pass_network(fig.add_subplot(grid[1, 0]), events, team, color, short_names)
        xt_map(fig.add_subplot(grid[1, 1]), events, team, color, xt_vmax)
        pass_map(fig.add_subplot(grid[2, 0]), events, team, color, "into_final_third")
        pass_map(fig.add_subplot(grid[2, 1]), events, team, color, "in_final_third")
        pass_map(fig.add_subplot(grid[3, 0]), events, team, color, "to_box")
        defensive_actions(fig.add_subplot(grid[3, 1]), events, team)

    # bottom strip: marker legend, how-to-read note, data credit
    ax = fig.add_subplot(page[1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    handles = [Line2D([0], [0], marker=m, linestyle="none", markersize=10,
                      markerfacecolor=fill, markeredgecolor=edge, label=kind)
               for kind, (m, fill, edge) in MARKERS.items()]
    handles.append(Line2D([0], [0], color=BLACK, lw=1.3, ls=(0, (5, 3)),
                          label="Average height"))
    ax.legend(handles=handles, loc="upper left", ncol=7, frameon=False, fontsize=15,
              labelcolor=BLACK, bbox_to_anchor=(0.0, 1.0), columnspacing=1.6,
              handletextpad=0.4)
    ax.text(0.0, 0.08, "Team maps attack upward   ·   xT added = value of end zone "
            "minus start zone (completed passes and carries, positive gains only)"
            f"   ·   {credit}", ha="left", va="bottom", fontsize=14, color=GRAY)

    fig.savefig(save_as or f"match_report_{match_id}.png", dpi=120,
                facecolor=BACKGROUND, bbox_inches="tight", pad_inches=0.4)
    plt.show()
