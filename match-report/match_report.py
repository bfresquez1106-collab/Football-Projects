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

Needs xt16.npy (the xT grid) in the same folder as this file.
Team names must match the data exactly (e.g. "Manchester United").
Every color lives in THEME and every text style in TYPE below: change them there.
The Barlow typeface ships in fonts/ (SIL Open Font License), so the page looks
the same on any machine without installing anything.
"""
import colorsys
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mplsoccer import Pitch
from statsbombpy import sb
from impect_events import impect_events, impect_short_names

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent

# ------------------------------------------------------------- THEME
# Rams x Eames: warm paper, near-black ink, one pair of team colors.
THEME = {
    "paper":    "#FFFCE9",     # page background (cream)
    "turf":     "#F7F2DB",     # pitch fill: one step darker, so pitches read as cards
    "ink":      "#1F1F1F",     # headline text, key marks
    "graphite": "#505468",     # secondary text
    "muted":    "#8A8878",     # tertiary text: axis ticks, footnotes
    "miss":     "#B4B2A2",     # missed passes: readable, but quiet
    "stone":    "#CBC9BA",     # quiet marks (olive-gray)
    "pitch":    "#B9B7A6",     # pitch lines
    "team_a":   "#355070",     # left team (navy)
    "team_b":   "#B26864",     # right team (brick red)
}
# Spare colors from the same set: green "#235C53", gold "#E8BF6D"

# Bundled typefaces: Barlow for reading, Barlow Condensed for labels and numbers
for _f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(_f))
_installed = {f.name for f in font_manager.fontManager.ttflist}
TEXT = [f for f in ["Barlow", "PT Sans", "Roboto", "Arial"] if f in _installed] + ["DejaVu Sans"]
DISPLAY = [f for f in ["Barlow Condensed", "Roboto Condensed", "Arial Narrow"]
           if f in _installed] + ["DejaVu Sans"]

# One-knob sizing: raise these to make text and lines bigger everywhere.
FS = 1.0    # font scale
LW = 1.6    # line-width scale

# The type scale. Every piece of text on the page uses one of these.
#            family    size  weight
TYPE = {
    "score":   (DISPLAY, 76, "bold"),
    "team":    (DISPLAY, 46, "bold"),
    "kicker":  (DISPLAY, 17, "semibold"),
    "section": (DISPLAY, 24, "bold"),
    "label":   (DISPLAY, 16, "semibold"),
    "value":   (DISPLAY, 16, "medium"),
    "big_num": (DISPLAY, 27, "bold"),
    "stat":    (DISPLAY, 21, "semibold"),
    "name":    (TEXT,    12.5, "semibold"),
    "body":    (TEXT,    14, "regular"),
    "small":   (TEXT,    12.5, "regular"),
}


def _t(style, **extra):
    """Text kwargs for one entry of TYPE (scaled by FS)."""
    family, size, weight = TYPE[style]
    return {"fontfamily": family, "fontsize": size * FS, "fontweight": weight, **extra}


# hand-made label fixes that nicknames in the lineups do not cover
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

NX, NY = 16, 12
try:
    XT16 = np.load(HERE / "xt16.npy")
except FileNotFoundError:
    XT16 = None          # needed only for the xT map


# ----------------------------------------------------- small helpers

def _canvas(ax, **pitch_kwargs):
    """A themed pitch: draws on a new figure, or on the ax it is given."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color=THEME["turf"],
                  line_color=THEME["pitch"], linewidth=0.9, pad_top=0.5,
                  pad_bottom=0.5, pad_left=0.5, pad_right=0.5, **pitch_kwargs)
    if ax is None:
        fig, ax = pitch.draw(figsize=(10, 7))
        fig.set_facecolor(THEME["paper"])
    else:
        pitch.draw(ax=ax)
    return pitch, ax


def _title(ax, label, value=None, color=None):
    """Panel title: an uppercase label on the left, its headline number on the right."""
    ax.set_title(label.upper(), loc="left", pad=8, color=THEME["ink"], **_t("label"))
    if value is not None:
        ax.set_title(value, loc="right", pad=8, color=color or THEME["graphite"],
                     **_t("value"))


def _ramp(color):
    """Heatmap ramp: fades from the pitch color into a team color.

    The hue stays the team's own all the way up (a plain blend of cream and a
    dark navy passes through gray), so low values read as pale blue or pale red.
    """
    h, s_end, v_end = colorsys.rgb_to_hsv(*to_rgb(color))
    _, _, v_base = colorsys.rgb_to_hsv(*to_rgb(THEME["turf"]))
    stops = []
    for t in np.linspace(0, 1, 9):
        if t == 0:
            stops.append(to_rgb(THEME["turf"]))
        else:
            stops.append(colorsys.hsv_to_rgb(h, s_end * t ** 0.7,
                                             v_base + (v_end - v_base) * t))
    return LinearSegmentedColormap.from_list("ramp", stops)


def _tint(color, amount):
    """Mix a color toward the paper: amount 0 = the color, 1 = paper."""
    c, p = np.array(to_rgb(color)), np.array(to_rgb(THEME["paper"]))
    return tuple(c + (p - c) * amount)


def _halo(width=3):
    """Paper-colored outline so labels stay readable over marks."""
    return [pe.withStroke(linewidth=width * LW, foreground=THEME["turf"])]


def _text_row(ax, x, y, parts, gap=0.0, ha="left", va="baseline"):
    """Write several differently-styled strings side by side on one line.

    parts: list of (text, kwargs). x, y are in axes coordinates; ha="left"
    starts the row at x, ha="right" ends it there. Returns the row's right edge.
    """
    renderer = ax.figure.canvas.get_renderer()
    width_of = []
    for text, kw in parts:
        t = ax.text(0, 0, text, transform=ax.transAxes, **kw)
        width_of.append(t.get_window_extent(renderer).width / ax.bbox.width)
        t.remove()
    total = sum(width_of) + gap * (len(parts) - 1)
    cursor = x - total if ha == "right" else x
    for (text, kw), w in zip(parts, width_of):
        ax.text(cursor, y, text, transform=ax.transAxes, ha="left", va=va, **kw)
        cursor += w + gap
    return cursor - gap


def _blank(ax):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return ax


def _xy(df, col="location", names=("x", "y")):
    """Split a column of [x, y] lists into two float columns."""
    df[names[0]] = df[col].apply(lambda loc: loc[0])
    df[names[1]] = df[col].apply(lambda loc: loc[1])
    return df


def _clock(events):
    """Match time in minutes, running on through the halves (46', 47', ...)."""
    t = events["minute"] + events["second"].fillna(0) / 60
    # some feeds restart the clock each half: push later periods forward
    for period, start in [(2, 45), (3, 90), (4, 105)]:
        here = events["period"] == period
        if here.any() and t[here].min() < start - 5:
            t[here] += start
    return t


# ---------------------------------------------------------------- xT

def zone(x, y):
    col = np.clip((np.asarray(x) / 120 * NX).astype(int), 0, NX - 1)
    row = np.clip((np.asarray(y) / 80 * NY).astype(int), 0, NY - 1)
    return row * NX + col


def zone_xt(x, y):
    return XT16.ravel()[zone(x, y)]


def xt_moves(events, team):
    # completed passes (no outcome) plus all carries
    m = events[(events["team"] == team) & events["type"].isin(["Pass", "Carry"])].copy()
    m = m[m["pass_outcome"].isna()]
    m["end"] = m["pass_end_location"].combine_first(m["carry_end_location"])
    m = m.dropna(subset=["location", "end"])
    m = _xy(_xy(m), "end", ("end_x", "end_y"))

    # value of where it ended minus value of where it started
    m["xt"] = zone_xt(m["end_x"], m["end_y"]) - zone_xt(m["x"], m["y"])

    # progressive moves only, as in Soccermatics
    return m[m["xt"] > 0]


def xt_pitch(events, team, color, ax=None, top_labels=6, vmax=None):
    m = xt_moves(events, team)
    pitch, ax = _canvas(ax, line_zorder=2)

    stat = pitch.bin_statistic(m["x"], m["y"], values=m["xt"],
                               statistic="sum", bins=(8, 6))
    pitch.heatmap(stat, ax=ax, cmap=_ramp(color), edgecolors=THEME["paper"],
                  linewidth=1.2, vmin=0, vmax=vmax, zorder=1)

    # label only the hottest zones: numbers everywhere read as noise
    values = stat["statistic"]
    top = vmax if vmax else values.max()
    cutoff = np.sort(values.ravel())[-top_labels] if values.size >= top_labels else 0
    for (r, c), v in np.ndenumerate(values):
        if v >= cutoff and v > 0:
            dark = v / top > 0.5
            ax.text(stat["cx"][r, c], stat["cy"][r, c], f"{v:.2f}", ha="center",
                    va="center", zorder=3, **_t("value"),
                    color=THEME["paper"] if dark else THEME["ink"])

    _title(ax, "xT added by start zone", f"{m['xt'].sum():.2f} total", color)
    return ax


# ------------------------------------------------------- pass panels

ZONES = {
    "in_final_third":   ("Passes in final third",
                         lambda p: p["x"] >= 80),
    "into_final_third": ("Passes into final third",
                         lambda p: (p["x"] < 80) & (p["end_x"] >= 80)),
    "to_box":           ("Passes to the box",
                         lambda p: (p["end_x"] >= 102) & p["end_y"].between(18, 62)),
}


def pass_panel(events, team, color, zone, ax=None):
    title, rule = ZONES[zone]

    p = events[(events["team"] == team) & (events["type"] == "Pass")]
    p = p.dropna(subset=["pass_end_location"]).copy()
    p = _xy(_xy(p), "pass_end_location", ("end_x", "end_y"))

    p = p[rule(p)]
    done = p["pass_outcome"].isna()

    pitch, ax = _canvas(ax)

    # misses: thin quiet comets underneath, ending in a small cross
    miss, hit = p[~done], p[done]
    pitch.lines(miss["x"], miss["y"], miss["end_x"], miss["end_y"], lw=1.1,
                comet=True, transparent=True, alpha_start=0.05, alpha_end=0.9,
                color=THEME["miss"], zorder=1, ax=ax)
    pitch.scatter(miss["end_x"], miss["end_y"], marker="x", s=14, lw=0.9,
                  color=THEME["miss"], zorder=1, ax=ax)

    # completed passes: comets that fade in toward the receiver, which gives
    # direction without arrowheads; longer passes get a heavier line
    length = np.hypot(hit["end_x"] - hit["x"], hit["end_y"] - hit["y"])
    cuts = length.quantile([1 / 3, 2 / 3]).to_numpy() if len(hit) >= 3 else [0, 0]
    for lo, hi, w in [(-1, cuts[0], 1.1), (cuts[0], cuts[1], 1.7), (cuts[1], 1e9, 2.4)]:
        grp = hit[(length > lo) & (length <= hi)]
        pitch.lines(grp["x"], grp["y"], grp["end_x"], grp["end_y"], lw=w,
                    comet=True, transparent=True, alpha_start=0.08, alpha_end=0.95,
                    color=color, zorder=2, ax=ax)

    rate = f"  ({done.mean() * 100:.0f}%)" if len(p) else ""
    _title(ax, title, f"{done.sum()}/{len(p)}{rate}", color)
    return ax


# ------------------------------------------------------- pass network

def pass_network(events, team, color, short_names=None, min_passes=5, max_links=14, ax=None):
    short_names = short_names or {}

    p = events[(events["team"] == team) & (events["type"] == "Pass")].copy()
    p = p[p["pass_outcome"].isna()]
    p = _xy(p.dropna(subset=["pass_recipient", "location"]))

    avg = p.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), n=("type", "count"))

    subs = events[(events["team"] == team) & (events["type"] == "Substitution")]
    came_on = set(subs["substitution_replacement"].dropna())

    pairs = p.groupby(["player", "pass_recipient"]).size().reset_index(name="count")
    pairs = pairs[pairs["count"] >= min_passes].nlargest(max_links, "count")

    pitch, ax = _canvas(ax)
    _title(ax, "Pass network", f"links = {min_passes}+ passes", THEME["graphite"])

    # links: weight and opacity both rise with the count, so the spine of the
    # team's passing stands out and one-off links fade back
    top = pairs["count"].max() if len(pairs) else 1
    for _, row in pairs.sort_values("count").iterrows():
        a, b = row["player"], row["pass_recipient"]
        if a in avg.index and b in avg.index:
            share = row["count"] / top
            pitch.lines(avg.loc[a, "x"], avg.loc[a, "y"], avg.loc[b, "x"], avg.loc[b, "y"],
                        lw=1 + share * 7, color=color, alpha=0.25 + 0.6 * share,
                        zorder=1, capstyle="round", ax=ax)

    # starters filled, substitutes hollow (same color, so the team stays readable)
    sub = avg.index.isin(came_on)
    size = 70 + avg["n"] * 9
    pitch.scatter(avg.loc[~sub, "x"], avg.loc[~sub, "y"], s=size[~sub], color=color,
                  edgecolors=THEME["turf"], linewidth=1.6, zorder=2, ax=ax)
    pitch.scatter(avg.loc[sub, "x"], avg.loc[sub, "y"], s=size[sub], color=THEME["turf"],
                  edgecolors=color, linewidth=1.6, zorder=2, ax=ax)

    # labels: above the dot, else below, else further out; each candidate is
    # measured at its real size and skipped if it would overlap a placed label
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    style = dict(**_t("name"), color=THEME["ink"], path_effects=_halo(), zorder=4)
    boxes = []
    for name, row in avg.sort_values("n", ascending=False).iterrows():
        label = short_names.get(name, name.split()[-1])
        spots = []
        for r in (3.5, 7, 11, 15, 20):
            spots += [(0, -r, "center", "bottom"), (0, r, "center", "top"),
                      (r * 0.85, 0, "left", "center"), (-r * 0.85, 0, "right", "center"),
                      (r * 0.7, -r * 0.8, "left", "bottom"), (-r * 0.7, -r * 0.8, "right", "bottom"),
                      (r * 0.7, r * 0.8, "left", "top"), (-r * 0.7, r * 0.8, "right", "top")]
        for dx, dy, ha, va in spots:
            t = ax.text(row["x"] + dx, row["y"] + dy, label, ha=ha, va=va, **style)
            bb = t.get_window_extent(renderer).expanded(1.08, 1.15)
            if not any(bb.overlaps(other) for other in boxes):
                break
            t.remove()
        else:
            t = ax.text(row["x"], row["y"] - 3.5, label, ha="center", va="bottom", **style)
            bb = t.get_window_extent(renderer)
        boxes.append(bb)

    return ax


# ----------------------------------------------------------- shot maps

def shot_map(events, left_team, right_team, left_color, right_color,
             short_names=None, ax=None):
    """Both teams on one pitch. Dot size = xG, filled = goal."""
    short_names = short_names or {}
    shots = _xy(events[(events["type"] == "Shot") & (events["period"] < 5)].copy())

    pitch, ax = _canvas(ax)

    totals = {}
    for team, color, flip in [(right_team, right_color, False),
                              (left_team, left_color, True)]:
        s_ = shots[shots["team"] == team]
        x, y = s_["x"], s_["y"]
        if flip:                                   # left team attacks the left goal
            x, y = 120 - x, 80 - y
        goal = s_["shot_outcome"] == "Goal"
        size = s_["shot_statsbomb_xg"] * 2200 + 30

        pitch.scatter(x[~goal], y[~goal], s=size[~goal], color=_tint(color, 0.8),
                      edgecolors=color, linewidths=1.2, alpha=0.9, zorder=2, ax=ax)
        pitch.scatter(x[goal], y[goal], s=size[goal], color=color,
                      edgecolors=THEME["ink"], linewidths=1.4, zorder=3, ax=ax)

        placed = []   # label anchors so close scorers do not overprint
        for player, grp in s_[goal].groupby("player"):
            top = grp["shot_statsbomb_xg"].idxmax()
            name = short_names.get(player, player.split()[-1])
            if len(grp) > 1:
                name += f" ×{len(grp)}"
            lx, ly = x[top] + 3.5, y[top] - 3
            for px, py in placed:
                if abs(lx - px) < 14 and abs(ly - py) < 4.5:
                    ly = py + 4.5
            placed.append((lx, ly))
            ax.text(lx, ly, name, color=THEME["ink"], path_effects=_halo(),
                    zorder=4, **_t("name"))

        totals[team] = s_["shot_statsbomb_xg"].sum()

    ax.set_title(f"{totals[left_team]:.2f}", loc="left", pad=8, color=left_color,
                 **_t("big_num"))
    ax.set_title(f"{totals[right_team]:.2f}", loc="right", pad=8, color=right_color,
                 **_t("big_num"))
    ax.set_title("SHOTS  ·  SIZE = xG", loc="center", pad=12,
                 color=THEME["ink"], **_t("label"))
    return ax


def xg_race(events, left_team, right_team, left_color, right_color,
            short_names=None, ax=None):
    """Cumulative xG through the match, with goals marked on each line."""
    short_names = short_names or {}
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3), facecolor=THEME["paper"])
    ax.set_facecolor(THEME["paper"])

    played = events[events["period"] < 5]
    clock = _clock(played)
    end = max(90.0, float(np.ceil(clock.max())))

    for team, color in [(left_team, left_color), (right_team, right_color)]:
        s_ = played[(played["team"] == team) & (played["type"] == "Shot")].copy()
        s_["t"] = clock[s_.index]
        s_ = s_.sort_values("t")
        t = np.r_[0, s_["t"].to_numpy(), end]
        xg = np.r_[0, s_["shot_statsbomb_xg"].fillna(0).cumsum().to_numpy()]
        xg = np.r_[xg, xg[-1]]
        ax.step(t, xg, where="post", color=color, lw=1.6 * LW, solid_joinstyle="miter",
                zorder=3)
        ax.fill_between(t, xg, step="post", color=color, alpha=0.07, lw=0, zorder=1)

        # goals: a dot on the line, scorer and minute just above it
        cum = s_["shot_statsbomb_xg"].fillna(0).cumsum()
        for i, row in s_[s_["shot_outcome"] == "Goal"].iterrows():
            ax.scatter(row["t"], cum[i], s=95, color=color, edgecolors=THEME["paper"],
                       linewidths=1.6, zorder=4)
            who = short_names.get(row["player"], str(row["player"]).split()[-1])
            ax.annotate(f"{who} {int(row['minute']) + 1}'", (row["t"], cum[i]),
                        xytext=(-6, 7), textcoords="offset points", ha="right",
                        va="bottom", color=THEME["ink"], **_t("small"),
                        path_effects=[pe.withStroke(linewidth=4, foreground=THEME["paper"])],
                        zorder=5)

    ax.axvline(45, color=THEME["stone"], lw=1, ls=(0, (2, 3)), zorder=0)
    ax.text(45, 1.0, " HT", transform=ax.get_xaxis_transform(), va="top",
            color=THEME["muted"], **_t("small"))

    ax.set_xlim(0, end)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90] + ([105, 120] if end > 100 else []))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}'")
    ax.grid(axis="y", color=THEME["stone"], lw=0.6, alpha=0.6)
    ax.tick_params(colors=THEME["muted"], length=0, labelsize=12 * FS, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(THEME["graphite"])
    ax.set_title("xG RACE", loc="left", pad=8, color=THEME["ink"], **_t("label"))
    ax.set_title("cumulative xG by minute", loc="right", pad=8,
                 color=THEME["graphite"], **_t("value"))
    return ax


# ------------------------------------------------- PPDA and stats table

def ppda(events, team, zone_x=48):
    # passes the opponent makes in their own 60% of the pitch
    opp = events[(events["type"] == "Pass") & (events["team"] != team)]
    opp_x = opp["location"].apply(lambda loc: loc[0])
    passes_allowed = (opp_x <= 120 - zone_x).sum()

    # our defensive actions in the pressing zone
    mine = events[events["team"] == team]
    is_tackle = (mine["type"] == "Duel") & (mine["duel_type"] == "Tackle")
    is_action = is_tackle | mine["type"].isin(["Interception", "Foul Committed"])
    acts = mine[is_action].dropna(subset=["location"])
    actions = (acts["location"].apply(lambda loc: loc[0]) >= zone_x).sum()

    return passes_allowed / actions if actions else np.nan


def team_stats(events, left_team, right_team):
    """The numbers in the stats table: {label: (left, right, fmt, better)}.

    better is "high", "low" or None (no side is better, e.g. fouls).
    """
    teams = [left_team, right_team]
    passes = _xy(events[events["type"] == "Pass"].dropna(subset=["location"]).copy())
    n_pass = {t: (passes["team"] == t).sum() for t in teams}
    n_ft = {t: ((passes["team"] == t) & (passes["x"] >= 80)).sum() for t in teams}

    def per_team(fn):
        return tuple(fn(t) for t in teams)

    def shots(t):
        return events[(events["team"] == t) & (events["type"] == "Shot")]

    def mine(t):
        return passes[passes["team"] == t]

    return {
        "Shots":        (*per_team(lambda t: len(shots(t))), "{:.0f}", "high"),
        "xG":           (*per_team(lambda t: shots(t)["shot_statsbomb_xg"].sum()), "{:.2f}", "high"),
        "xG per shot":  (*per_team(lambda t: shots(t)["shot_statsbomb_xg"].mean()), "{:.2f}", "high"),
        "Possession %": (*per_team(lambda t: n_pass[t] / max(1, sum(n_pass.values())) * 100), "{:.0f}", "high"),
        "Field tilt %": (*per_team(lambda t: n_ft[t] / max(1, sum(n_ft.values())) * 100), "{:.0f}", "high"),
        "Crosses":      (*per_team(lambda t: (mine(t)["pass_cross"] == True).sum()), "{:.0f}", "high"),
        "Corners":      (*per_team(lambda t: (mine(t)["pass_type"] == "Corner").sum()), "{:.0f}", "high"),
        "Fouls":        (*per_team(lambda t: ((events["team"] == t) & (events["type"] == "Foul Committed")).sum()), "{:.0f}", None),
        "PPDA":         (*per_team(lambda t: ppda(events, t)), "{:.1f}", "low"),
    }


def stats_panel(events, left_team, right_team, left_color, right_color, ax,
                left_label=None, right_label=None):
    """Mirrored table: left value | label | right value, a split bar under each row.

    The better side of each row is set bold in its team color; the other side
    stays quiet, so the eye lands on who won each stat.
    """
    stats = team_stats(events, left_team, right_team)
    _blank(ax)

    n = len(stats)
    head = 0.95
    step = (head - 0.02) / (n + 0.4)

    ax.text(0, head, (left_label or left_team).upper(), ha="left", va="center",
            color=left_color, **_t("label"))
    ax.text(1, head, (right_label or right_team).upper(), ha="right", va="center",
            color=right_color, **_t("label"))
    ax.text(0.5, head, "TEAM STATS", ha="center", va="center", color=THEME["ink"],
            **_t("label"))
    ax.plot([0, 1], [head - step * 0.45] * 2, color=THEME["ink"], lw=0.9 * LW,
            clip_on=False, solid_capstyle="butt")

    for i, (label, (a, b, fmt, better)) in enumerate(stats.items()):
        y = head - step * (i + 1)
        lead = None
        if better and not (np.isnan(a) or np.isnan(b)) and a != b:
            lead = "left" if (a > b) == (better == "high") else "right"

        for value, side, color in [(a, "left", left_color), (b, "right", right_color)]:
            win = lead == side
            ax.text(0 if side == "left" else 1, y + step * 0.08,
                    "–" if np.isnan(value) else fmt.format(value),
                    ha=side, va="center",
                    **_t("stat", color=color if win else THEME["graphite"],
                         fontweight="bold" if win else "regular"))
        ax.text(0.5, y + step * 0.08, label, ha="center", va="center",
                color=THEME["graphite"], **_t("body"))

        # split bar: each team's share of the row (skipped for rates like PPDA)
        if better != "low" and a + b > 0:
            share = a / (a + b)
            bar_y, bar_h, gap = y - step * 0.34, step * 0.11, 0.004
            ax.add_patch(Rectangle((0, bar_y), share - gap, bar_h, lw=0,
                                   color=left_color if lead != "right" else _tint(left_color, 0.6)))
            ax.add_patch(Rectangle((share + gap, bar_y), 1 - share - gap, bar_h, lw=0,
                                   color=right_color if lead != "left" else _tint(right_color, 0.6)))
    return ax


# ------------------------------------------------- defensive actions

STYLES = {               # kind: (marker, filled?)  -- drawn in the team color
    "Won tackle":    ("o", True),
    "Interception":  ("D", True),
    "Ball recovery": ("o", False),
    "Block":         ("v", False),
    "Clearance":     ("s", False),
    "Lost tackle":   ("X", None),          # None: drawn in quiet gray
}
WON = ["Won", "Success In Play", "Success Out"]
LOST = ["Lost In Play", "Lost Out"]


def defensive_actions(events, team, ax=None, legend=True, color=None):
    color = color or THEME["ink"]
    d = _xy(events[events["team"] == team].dropna(subset=["location"]).copy())

    is_tackle = (d["type"] == "Duel") & (d["duel_type"] == "Tackle")
    d["kind"] = np.select(
        [d["type"] == "Ball Recovery",
         d["type"] == "Clearance",
         d["type"] == "Interception",
         d["type"] == "Block",
         is_tackle & d["duel_outcome"].isin(WON),
         is_tackle & d["duel_outcome"].isin(LOST)],
        ["Ball recovery", "Clearance", "Interception", "Block",
         "Won tackle", "Lost tackle"],
        default="other")
    d = d[d["kind"] != "other"]

    pitch, ax = _canvas(ax)

    avg_x = d.loc[d["kind"] != "Clearance", "x"].mean()
    # shade the zone behind the average line very lightly: the "block"
    ax.axvspan(0, avg_x, ymin=0.006, ymax=0.994, color=color, alpha=0.06, lw=0, zorder=0.5)
    ax.axvline(avg_x, color=color, lw=1.4 * LW, ls=(0, (4, 3)), zorder=2)
    ax.text(avg_x, 81.5, f"avg. height {avg_x / 120 * 100:.0f}% ", ha="right",
            va="top", color=color, **_t("small"), path_effects=_halo(2), zorder=5)

    for kind, (marker, filled) in STYLES.items():
        k = d[d["kind"] == kind]
        if filled is None:
            face, edge = THEME["miss"], THEME["miss"]
        else:
            face, edge = (color if filled else THEME["turf"]), color
        pitch.scatter(k["x"], k["y"], marker=marker, s=48, facecolors=face,
                      edgecolors=edge, linewidths=1.1, label=kind, zorder=3, ax=ax)

    if legend:
        ax.legend(loc="lower right", fontsize=9 * FS, framealpha=0.9)
    _title(ax, "Defensive actions", f"{len(d)}", color)
    return ax


# --------------------------------------------------- the whole page

def goals(events, team):
    shot_goals = ((events["team"] == team) & (events["type"] == "Shot")
                  & (events["shot_outcome"] == "Goal") & (events["period"] < 5)).sum()
    own_goals = ((events["team"] == team) & (events["type"] == "Own Goal For")).sum()
    return shot_goals + own_goals


def scorers(events, team, short_names):
    """'Milito 35' 70'' style line for the header (own goals marked OG)."""
    g = events[(events["team"] == team) & (events["period"] < 5)
               & (((events["type"] == "Shot") & (events["shot_outcome"] == "Goal"))
                  | (events["type"] == "Own Goal For"))].copy()
    g["t"] = _clock(g) if len(g) else []
    by_player = {}
    for _, row in g.sort_values("t").iterrows():
        who = ("OG" if row["type"] == "Own Goal For" or not isinstance(row["player"], str)
               else short_names.get(row["player"], row["player"].split()[-1]))
        by_player.setdefault(who, []).append(f"{int(row['minute']) + 1}'")
    return "   ".join(f"{who} {' '.join(mins)}" for who, mins in by_player.items())


def auto_short_names(match_id):
    lineups = sb.lineups(match_id=match_id)
    frames = lineups.values() if isinstance(lineups, dict) else [lineups]
    names = {}
    for df in frames:
        for _, row in df.iterrows():
            nick = row["player_nickname"]
            label = nick if isinstance(nick, str) else row["player_name"]
            names[row["player_name"]] = label.split()[-1]
    return names


def _header(ax, events, left, right, left_name, right_name, left_color, right_color,
            short_names, subtitle):
    """Kicker, then 'Team A  2–0  Team B' as the headline, scorers below."""
    _blank(ax)
    if subtitle:
        ax.text(0, 1.04, subtitle.upper(), ha="left", va="top", color=THEME["graphite"],
                **_t("kicker"))

    end = _text_row(ax, 0, 0.30, [
        (left_name, dict(**_t("team"), color=left_color)),
        (f"{goals(events, left)}–{goals(events, right)}",
         dict(**_t("score"), color=THEME["ink"])),
        (right_name, dict(**_t("team"), color=right_color)),
    ], gap=0.018)

    # scorers on one line under the headline, each in its team color
    parts = []
    for team, color in [(left, left_color), (right, right_color)]:
        line = scorers(events, team, short_names)
        if line:
            parts += [("● ", dict(**_t("body"), color=color)),
                      (line + "      ", dict(**_t("body"), color=THEME["graphite"]))]
    if parts:
        _text_row(ax, 0, -0.04, parts)

    # right: a key-number strip, xG first because it qualifies the score
    xg = team_stats(events, left, right)["xG"]
    _text_row(ax, 1, 0.30, [
        ("xG  ", dict(**_t("label"), color=THEME["graphite"])),
        (f"{xg[0]:.2f}", dict(**_t("big_num"), color=left_color)),
        ("  –  ", dict(**_t("big_num"), color=THEME["stone"])),
        (f"{xg[1]:.2f}", dict(**_t("big_num"), color=right_color)),
    ], ha="right")
    return end


def _team_strip(ax, name, color, note):
    """Section header above each team's six maps: name, a colored rule, a note."""
    _blank(ax)
    ax.text(0, 0.35, name.upper(), ha="left", va="baseline", color=color, **_t("section"))
    ax.text(1, 0.35, note, ha="right", va="baseline", color=THEME["graphite"], **_t("body"))
    ax.plot([0, 1], [0.05, 0.05], color=color, lw=2.2 * LW, clip_on=False,
            solid_capstyle="butt")


def _footer(ax, credit):
    _blank(ax)
    gray = THEME["graphite"]
    handles = [
        Line2D([0], [0], color=gray, lw=2.4, label="Completed pass (fades in toward receiver)"),
        Line2D([0], [0], color=THEME["miss"], lw=1.2, marker="x", markersize=6,
               markevery=[1], label="Missed pass"),
    ]
    for kind, (m, filled) in STYLES.items():
        if filled is None:
            face = edge = THEME["miss"]
        else:
            face, edge = (gray if filled else THEME["paper"]), gray
        handles.append(Line2D([0], [0], marker=m, linestyle="none", markersize=9,
                              markerfacecolor=face, markeredgecolor=edge, label=kind))
    handles.append(Line2D([0], [0], color=gray, lw=1.4, ls=(0, (4, 3)),
                          label="Avg. defensive height"))
    ax.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
              bbox_to_anchor=(0.0, 1.05), columnspacing=1.5, handletextpad=0.5,
              handlelength=1.8, labelcolor=THEME["ink"],
              prop={"family": TEXT, "size": 12.5 * FS})
    ax.text(0, 0.0, "All pitch maps attack left to right, except the shot map   ·   "
            "xT added = value of end zone minus start zone (completed passes and "
            "carries, gains only)   ·   PPDA: lower = more pressing",
            ha="left", va="bottom", color=THEME["muted"], **_t("small"))
    ax.text(1, 0.0, credit, ha="right", va="bottom", color=THEME["muted"], **_t("small"))


def match_report(match_id, left, right, left_color=None, right_color=None,
                 short_names=None, subtitle=None, save_as=None, xt_vmax=None,
                 source="statsbomb", data_dir=None, labels=None, show=True):
    left_color = left_color or THEME["team_a"]
    right_color = right_color or THEME["team_b"]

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
              "duel_outcome", "shot_type", "substitution_replacement", "second"]:
        if c not in events.columns:
            events[c] = np.nan

    # stop early, with a clear message, if a team name is wrong
    for t in (left, right):
        if t not in set(events["team"]):
            raise ValueError(f"'{t}' not found. Teams here: "
                             f"{sorted(events['team'].dropna().unique())}")

    left_name, right_name = labels.get(left, left), labels.get(right, right)
    stats = team_stats(events, left, right)

    rc = {"font.family": "sans-serif", "font.sans-serif": TEXT,
          "axes.titlecolor": THEME["ink"], "text.color": THEME["ink"]}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(24, 20), facecolor=THEME["paper"])

        # page: header band / body / footer
        page = fig.add_gridspec(3, 1, height_ratios=[0.1, 1, 0.04], hspace=0.04,
                                left=0.022, right=0.982, top=0.975, bottom=0.018)
        _header(fig.add_subplot(page[0]), events, left, right, left_name, right_name,
                left_color, right_color, short_names, subtitle)

        # body: a left rail with the match-level view, then one block per team
        body = page[1].subgridspec(1, 2, width_ratios=[1.22, 3], wspace=0.06)
        rail = body[0].subgridspec(3, 1, height_ratios=[1.15, 1.0, 0.72], hspace=0.2)
        stats_panel(events, left, right, left_color, right_color,
                    ax=fig.add_subplot(rail[0]), left_label=left_name, right_label=right_name)
        shot_map(events, left, right, left_color, right_color, short_names,
                 ax=fig.add_subplot(rail[1]))
        xg_race(events, left, right, left_color, right_color, short_names,
                ax=fig.add_subplot(rail[2]))

        # one shared xT color scale so the two teams stay comparable
        if xt_vmax is None:
            tops = []
            for t in (left, right):
                m = xt_moves(events, t)
                h, _, _ = np.histogram2d(m["x"], m["y"], bins=(8, 6),
                                         range=[[0, 120], [0, 80]], weights=m["xt"])
                tops.append(h.max())
            xt_vmax = max(0.1, round(max(tops) * 1.05, 2))

        teams = body[1].subgridspec(2, 1, hspace=0.1)
        for i, (team, name, color) in enumerate([(left, left_name, left_color),
                                                 (right, right_name, right_color)]):
            block = teams[i].subgridspec(3, 3, height_ratios=[0.1, 1, 1],
                                         hspace=0.3, wspace=0.07)
            poss, tilt = stats["Possession %"][i], stats["Field tilt %"][i]
            _team_strip(fig.add_subplot(block[0, :]), name, color,
                        f"{poss:.0f}% possession   ·   {tilt:.0f}% field tilt   "
                        f"·   PPDA {stats['PPDA'][i]:.1f}")
            pass_network(events, team, color, short_names, ax=fig.add_subplot(block[1, 0]))
            pass_panel(events, team, color, "in_final_third", ax=fig.add_subplot(block[1, 1]))
            pass_panel(events, team, color, "into_final_third", ax=fig.add_subplot(block[1, 2]))
            pass_panel(events, team, color, "to_box", ax=fig.add_subplot(block[2, 0]))
            defensive_actions(events, team, ax=fig.add_subplot(block[2, 1]), legend=False,
                              color=color)
            xt_pitch(events, team, color, ax=fig.add_subplot(block[2, 2]), vmax=xt_vmax)

        _footer(fig.add_subplot(page[2]), credit)

        fig.savefig(save_as or f"match_report_{match_id}.png", dpi=130,
                    facecolor=THEME["paper"], bbox_inches="tight", pad_inches=0.35)
        if show:
            plt.show()
    return fig
