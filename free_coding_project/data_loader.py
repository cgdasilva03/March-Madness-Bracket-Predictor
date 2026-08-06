import csv
import os
from statistics import mean
import re

## Values assigned for each round when tournament results are loaded
def round_to_value(text):
    text = text.lower()

    if "champ" in text:
        return 7
    elif "finals" in text:
        return 6
    elif "final four" in text:
        return 5
    elif "elite" in text:
        return 4
    elif "sweet" in text:
        return 3
    elif "r32" in text or "round of 32" in text:
        return 2
    elif "r64" in text:
        return 1
    else:
        return 0

def safe_float(value, default=None):
    """Safely convert values to float."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def clean_team_name(name):
    """Strip trailing numbers, whitespace, and non-breaking spaces."""
    name = name.replace("\xa0", " ")  # fix non-breaking spaces
    name = re.sub(r"\s+\d+$", "", name)  # remove trailing numbers
    return name.strip()

def normalize_team_names(d):
    """Converts all dictionary keys to lowercase for consistent matching"""
    return {k.lower(): v for k, v in d.items()}

def normalize(value, min_val, max_val):
    """Normalize value to 0–1 range."""
    if max_val == min_val:
        return 0.5
    return (value - min_val) / (max_val - min_val)

# -----------------------------
# Loading team stats
# -----------------------------

def load_team_stats(filename):
    teams = {}

    with open(filename, newline='', encoding='utf-8-sig') as file:
        # Find the header row that contains 'Team'
        while True:
            pos = file.tell()
            line = file.readline()
            if not line:
                raise ValueError("No header row containing 'Team' found in CSV")
            if "Team" in line:
                file.seek(pos)
                break

        reader = csv.DictReader(file)
        if "Team" not in reader.fieldnames:
            raise ValueError(f"'Team' column not found in headers: {reader.fieldnames}")

        # Clean the fieldnames (strip extra spaces)
        reader.fieldnames = [f.strip() for f in reader.fieldnames]

        for row in reader:
            raw_team = row.get("Team")
            if not raw_team:
                continue  # skip empty rows

            team_name = clean_team_name(raw_team)

            off = safe_float(row.get("ORtg"))
            deff = safe_float(row.get("DRtg"))
            pace = safe_float(row.get("AdjT"))
            sos = safe_float(row.get("NetRtg"))
            kenpom_rank = safe_float(row.get("Rk"))


            teams[team_name] = {
                "off": off,
                "def": deff,
                "pace": pace,
                "sos": sos,
                "kenpom_rank": kenpom_rank,
                "net": 0 if off is None or deff is None else off - deff
            }

        return teams

def add_kenpom_score(teams):
     max_rank = 363

     for team in teams:

         rank = teams[team].get("kenpom_rank")

         if rank is None:
             teams[team]["kenpom_score"] = 0.5
         else:
             teams[team]["kenpom_score"] = (max_rank - rank) / max_rank

# -----------------------------
# Loading tournament results
# -----------------------------

def load_tournament_results(filepath):
    """
    Loads tournament results.
    Returns a dictionary: team -> round reached.
    """
    results = {}

    with open(filepath, newline='', encoding='utf-8-sig') as file:
        # Find the header row that contains 'Team'
        while True:
            pos = file.tell()  # remember current position
            line = file.readline()
            if not line:  # EOF
                raise ValueError("No header row containing 'Team' found in CSV")
            if "Team" in line:
                # rewind file to the start of this header line
                file.seek(pos)
                break

        reader = csv.DictReader(file)
        if "Team" not in reader.fieldnames:
            raise ValueError(f"'Team' column not found in headers: {reader.fieldnames}")

        for row in reader:
            raw_team = row["Team"]
            if not raw_team:
                continue  # skip empty rows

            # Split by newline if round info is embedded
            parts = raw_team.split("\n")
            team_name = clean_team_name(parts[0])

            if len(parts) > 1:
                round_info = parts[1].strip()
                round_value = round_to_value(round_info)
            else:
                round_value = 0  # default if no info

            results[team_name] = round_value

    return results

# -----------------------------
# Data processing functions
# -----------------------------

def fill_missing_stats(teams):
    """
    Replaces missing stat values with column averages.
    """
    for stat in ["off", "def", "pace", "sos"]:
        values = [t[stat] for t in teams.values() if t[stat] is not None]
        if not values:
            continue
        avg = mean(values)

        for team in teams:
            if teams[team][stat] is None:
                teams[team][stat] = avg

def invert_defensive_efficiency(teams):
    """
    Lower defensive efficiency is better — invert it.
    """
    for team in teams:
        teams[team]["def"] = 200 - teams[team]["def"]


def normalize_team_stats(teams):
    """
    Normalizes all stats to 0–1.
    """
    stats = ["off", "def", "pace", "sos"]

    mins = {s: min(teams[t][s] for t in teams) for s in stats}
    maxs = {s: max(teams[t][s] for t in teams) for s in stats}

    for team in teams:
        for stat in stats:
            teams[team][stat] = normalize(
                teams[team][stat],
                mins[stat],
                maxs[stat]
            )

def filter_to_tournament_teams(teams, results):
    """Keeps only teams that appear in stats and results"""
    common = set(teams.keys()) & set(results.keys())

    filtered_teams = {team: teams[team] for team in common}
    filtered_results = {team: results[team] for team in common}

    return filtered_teams, filtered_results

# ----------------------------
# Master historical loader
# ----------------------------

def load_multiple_seasons(data_folder):
    """
    Loads all seasons found in the data folder.
    Returns a list of (teams, results) tuples.
    """
    historical_data = {}

    for filename in os.listdir(data_folder):

        full_path = os.path.join(data_folder, filename)

        if filename.endswith("_results.csv"):
            year = filename.split("_")[0]
            results = load_tournament_results(full_path)
            results = normalize_team_names(results)

            if year not in historical_data:
                historical_data[year] = {}

            historical_data[year]["results"] = results

        elif filename.endswith("_KP.csv"):
            year = filename.split("_")[0]
            stats = load_team_stats(full_path)
            stats = normalize_team_names(stats)
            fill_missing_stats(stats)
            invert_defensive_efficiency(stats)
            normalize_team_stats(stats)
            add_kenpom_score(stats)

            if year not in historical_data:
                historical_data[year] = {}

            historical_data[year]["stats"] = stats

    for year in historical_data:
        if "stats" in historical_data[year] and "results" in historical_data[year]:
            stats = historical_data[year]["stats"]
            results = historical_data[year]["results"]
            stats, results = filter_to_tournament_teams(stats, results)
            historical_data[year]["stats"] = stats
            historical_data[year]["results"] = results

    return historical_data

# -----------------------------
# Main script
# -----------------------------

if __name__ == "__main__":

        folder = "data"  # change to your actual folder name

        historical_data = load_multiple_seasons(folder)

        print("\n=== YEARS LOADED ===")
        print(historical_data.keys())

        for year in historical_data:
            print(f"\nYear: {year}")

            if "stats" in historical_data[year]:
                print("  Stats teams:", len(historical_data[year]["stats"]))

            if "results" in historical_data[year]:
                print("  Results teams:", len(historical_data[year]["results"]))