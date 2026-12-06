"""Read Impect open data (Bundesliga 2023/24) as a StatsBomb-shaped events table.

Why: match_report.py was written for StatsBomb events. This module converts
Impect's JSON into the same columns (type, team, player, location, ...), so every
map and stat in the report works on either source.

Get the data once:   git clone https://github.com/ImpectAPI/open-data.git
Then point data_dir at its "data" folder (default: ./open-data/data, or set the
IMPECT_DATA environment variable).

Credit Impect when you publish anything made with this data (see their LICENSE).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

DEFAULT_DIR = os.environ.get("IMPECT_DATA", "open-data/data")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dir(data_dir):
    return data_dir or DEFAULT_DIR


# Impect pitch: metres, centre = (0, 0), x -52.5..52.5, +y = attacker's left.
# StatsBomb pitch: 120 x 80, y = 0 at the attacker's left. "adjCoordinates" is
# already flipped so the acting team always attacks to the right, like StatsBomb.
def _xy(coords):
    if not coords:
        return None
    return [round((coords["x"] + 52.5) / 105 * 120, 2),
            round((34 - coords["y"]) / 68 * 80, 2)]


def _names(data_dir):
    d = _dir(data_dir)
    squads, players = {}, {}
    for f in glob.glob(f"{d}/squads/squads_*.json"):
        squads.update({s["id"]: s["name"] for s in _load(f)})
    for f in glob.glob(f"{d}/players/players_*.json"):
        players.update({p["id"]: p for p in _load(f)})
    return squads, players


def _player_name(players, pid):
    p = players.get(pid)
    if not p:
        return None
    return p.get("commonname") or f"{p.get('firstname', '')} {p.get('lastname', '')}".strip()


def impect_matches(data_dir=None, scores=False):
    """List every match: id, date, matchday, home/away. scores=True also reads
    all events to add the final score (slow once, then cached as a CSV)."""
    d = _dir(data_dir)
    squads, _ = _names(d)
    rows = []
    for f in glob.glob(f"{d}/matches/matches_*.json"):
        for m in _load(f):
            rows.append({"match_id": m["id"],
                         "date": m["scheduledDate"][:10],
                         "matchday": m["matchDay"]["name"],
                         "home_team": squads.get(m["homeSquadId"]),
                         "away_team": squads.get(m["awaySquadId"]),
                         "_home": m["homeSquadId"], "_away": m["awaySquadId"]})
    df = pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)

    if scores:
        cache = f"{d}/_scores.csv"
        if os.path.exists(cache):
            sc = pd.read_csv(cache)
        else:
            out = []
            for mid in df["match_id"]:
                ev = _load(f"{d}/events/events_{mid}.json")
                g = {}
                for e in ev:
                    if e["actionType"] == "GOAL":
                        g[e["squadId"]] = g.get(e["squadId"], 0) + 1
                    elif e["actionType"] == "OWN_GOAL":
                        # credited to the other team; find it from the match row
                        r = df[df["match_id"] == mid].iloc[0]
                        other = r["_away"] if e["squadId"] == r["_home"] else r["_home"]
                        g[other] = g.get(other, 0) + 1
                r = df[df["match_id"] == mid].iloc[0]
                out.append({"match_id": mid, "home_score": g.get(r["_home"], 0),
                            "away_score": g.get(r["_away"], 0)})
            sc = pd.DataFrame(out)
            sc.to_csv(cache, index=False)
        df = df.merge(sc, on="match_id")

    return df.drop(columns=["_home", "_away"])


def impect_events(match_id, data_dir=None):
    """One match as a StatsBomb-style events DataFrame."""
    d = _dir(data_dir)
    squads, players = _names(d)
    raw = _load(f"{d}/events/events_{match_id}.json")
    kpis = _load(f"{d}/events_kpis/events_kpis_{match_id}.json")
    lineup = _load(f"{d}/lineups/lineups_{match_id}.json")

    home, away = lineup["squadHome"]["id"], lineup["squadAway"]["id"]
    other = {home: away, away: home}

    xg, flags = {}, {}
    for k in kpis:
        if k["kpiId"] == 82:                      # SHOT_XG
            xg[k["eventId"]] = k["value"]
        elif k["kpiId"] in (94, 95):              # won / lost ground duel, per player
            flags.setdefault((k["eventId"], k["playerId"]), set()).add(k["kpiId"])

    PASS_LIKE = {"PASS": None, "CORNER": "Corner", "FREE_KICK": "Free Kick",
                 "THROW_IN": "Throw-in", "GOAL_KICK": "Goal Kick"}
    SIMPLE = {"INTERCEPTION": "Interception", "CLEARANCE": "Clearance",
              "BLOCK": "Block", "LOOSE_BALL_REGAIN": "Ball Recovery",
              "FOUL": "Foul Committed"}

    rows = []
    for e in raw:
        at = e["actionType"]
        sec = e["gameTime"]["gameTimeInSec"] if e.get("gameTime") else 0
        base = {"id": e["id"], "index": e["index"], "period": e["periodId"],
                "minute": int(sec // 60), "second": int(sec % 60),
                "team": squads.get(e["squadId"]),
                "player": _player_name(players, (e.get("player") or {}).get("id")),
                "position": (e.get("player") or {}).get("position"),
                "location": _xy((e.get("start") or {}).get("adjCoordinates"))}

        if at in PASS_LIKE:
            end = _xy((e.get("end") or {}).get("adjCoordinates"))
            recv = ((e.get("pass") or {}).get("receiver")) or {}
            teammate = recv.get("type") == "TEAMMATE"
            rows.append({**base, "type": "Pass", "pass_end_location": end,
                         # completed = reached a teammate
                         "pass_outcome": np.nan if teammate else "Incomplete",
                         "pass_recipient": _player_name(players, recv.get("playerId")) if teammate else np.nan,
                         "pass_cross": e["action"] in ("HIGH_CROSS", "LOW_CROSS"),
                         "pass_type": PASS_LIKE[at]})
        elif at == "DRIBBLE":
            if e.get("end") and e["result"] != "FAIL":
                rows.append({**base, "type": "Carry",
                             "carry_end_location": _xy(e["end"]["adjCoordinates"])})
        elif at == "SHOT":
            rows.append({**base, "type": "Shot",
                         "shot_statsbomb_xg": xg.get(e["id"], np.nan),
                         "shot_outcome": "Goal" if e["result"] == "SUCCESS" else "No Goal"})
        elif at == "OWN_GOAL":
            rows.append({**base, "type": "Own Goal For", "team": squads.get(other.get(e["squadId"]))})
        elif at == "GROUND_DUEL":
            got = flags.get((e["id"], (e.get("player") or {}).get("id")), set())
            outcome = "Won" if 94 in got else "Lost In Play" if 95 in got else np.nan
            rows.append({**base, "type": "Duel", "duel_type": "Tackle",
                         "duel_outcome": outcome})
        elif at in SIMPLE:
            rows.append({**base, "type": SIMPLE[at]})

    # substitutions: one row per player who came on
    for side in ("squadHome", "squadAway"):
        team = squads.get(lineup[side]["id"])
        for s in lineup[side].get("substitutions", []):
            if s["fromPosition"] == "BANK":
                rows.append({"type": "Substitution", "team": team, "period": 2,
                             "player": _player_name(players, s.get("exchangedPlayerId")),
                             "substitution_replacement": _player_name(players, s["playerId"]),
                             "index": 10 ** 6})

    df = pd.DataFrame(rows).sort_values("index").reset_index(drop=True)
    df["team"] = df["team"].astype(object)
    return df


def impect_short_names(match_id, data_dir=None):
    """Full name -> surname, for the map labels."""
    d = _dir(data_dir)
    _, players = _names(d)
    lineup = _load(f"{d}/lineups/lineups_{match_id}.json")
    names = {}
    for side in ("squadHome", "squadAway"):
        for p in lineup[side]["players"]:
            info = players.get(p["id"])
            if info:
                names[_player_name(players, p["id"])] = info.get("lastname") or info["commonname"]
    return names
