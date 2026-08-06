import random
import math
import csv
from statistics import mean
from collections import defaultdict
from data_loader import (
    load_multiple_seasons,
    fill_missing_stats,
    invert_defensive_efficiency,
    normalize_team_stats,
    normalize_team_names,
    load_team_stats,
    add_kenpom_score
)

TEMPERATURE = 4

FIRST_ROUND_MATCHUPS = [
    (1,16),
    (8,9),
    (5,12),
    (4,13),
    (6,11),
    (3,14),
    (7,10),
    (2,15)
]

# -----------------------------
# Loading Real Bracket
# -----------------------------
def load_seeds(filepath):
    seeds = {}

    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in reader:
            team = row["Team"].strip().lower()

            seeds[team] = {
                "seed": int(row["Seed"]),
                "region": row["Region"]
            }

    return seeds

def seed_strength(seed):
    return (17-seed) / 16

def build_region_bracket(region_teams, seeds):

    seed_map = {seeds[t]["seed"]: t for t in region_teams}

    bracket = []

    for s1, s2 in FIRST_ROUND_MATCHUPS:
        t1 = seed_map.get(s1)
        t2 = seed_map.get(s2)

        if t1 and t2:
            bracket.append((t1, t2))

    return bracket

# -----------------------------
# Bracket simulation
# -----------------------------

def simulate_bracket(teams, weights, seeds=None):
    """
    Simulate a single-elimination bracket using weighted team stats.
    """
    predicted = {team: 0 for team in teams}

    def team_score(team):
        s = teams[team]
        return (
            s['off'] * weights['off'] +
            s['def'] * weights['def'] +
            s['pace'] * weights['pace'] +
            s['sos'] * weights['sos'] +
            s["kenpom_score"] * weights["kenpom"]
        )

    # ==========================================================
    # MODE 1: RANDOM BRACKET (used for historical weight learning)
    # ==========================================================

    if seeds is None:

        remaining = list(teams.keys())
        random.shuffle(remaining)

        round_num = 1

        while len(remaining) > 1:

            next_round = []

            if len(remaining) % 2 == 1:
                next_round.append(remaining.pop())

            for i in range(0, len(remaining), 2):

                t1 = remaining[i]
                t2 = remaining[i+1]

                s1 = team_score(t1)
                s2 = team_score(t2)

                em_diff = teams[t1]["net"] - teams[t2]["net"]

                combined_diff = (s1 - s2) + 0.08 * em_diff

                prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

                winner = t1 if random.random() < prob else t2

                predicted[winner] = min(round_num,6)
                next_round.append(winner)

            remaining = next_round
            round_num += 1

        if remaining:
            predicted[remaining[0]] = round_num

        return predicted


    # ==========================================================
    # MODE 2: SEEDED NCAA BRACKET (used for predictions)
    # ==========================================================

    regions = {}

    for team in teams:

        if team not in seeds:
            continue

        region = seeds[team]["region"]

        if region not in regions:
            regions[region] = []

        regions[region].append(team)

    final_four = []

    for region in regions:

        matchups = build_region_bracket(regions[region], seeds)

        remaining = []

        # ---------- Round of 64 ----------

        for t1, t2 in matchups:

            s1 = team_score(t1)
            s2 = team_score(t2)

            em_diff = teams[t1]["net"] - teams[t2]["net"]
            seed1 = seeds[t1]["seed"]
            seed2 = seeds[t2]["seed"]

            seed_diff = seed_strength(seed1) - seed_strength(seed2)

            combined_diff = (s1 - s2) + 0.08 * em_diff + 0.35 * seed_diff

            prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

            winner = t1 if random.random() < prob else t2

            predicted[winner] = 1
            remaining.append(winner)

        round_num = 2

        # ---------- Rest of region ----------

        while len(remaining) > 1:

            next_round = []

            for i in range(0, len(remaining), 2):

                if i + 1 >= len(remaining):
                    next_round.append(remaining[i])
                    continue

                t1 = remaining[i]
                t2 = remaining[i + 1]

                s1 = team_score(t1)
                s2 = team_score(t2)

                em_diff = teams[t1]["net"] - teams[t2]["net"]
                seed1 = seeds[t1]["seed"]
                seed2 = seeds[t2]["seed"]

                seed_diff = seed_strength(seed1) - seed_strength(seed2)

                combined_diff = (s1 - s2) + 0.08 * em_diff + 0.15 * seed_diff

                prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

                winner = t1 if random.random() < prob else t2

                predicted[winner] = round_num
                next_round.append(winner)

            remaining = next_round
            round_num += 1

        final_four.append(remaining[0])

    # ==========================================================
    # FINAL FOUR + CHAMPIONSHIP
    # ==========================================================

    remaining = final_four
    round_num = 5

    while len(remaining) > 1:

        next_round = []

        for i in range(0, len(remaining), 2):

            if i + 1 >= len(remaining):
                next_round.append(remaining[i])
                continue

            t1 = remaining[i]
            t2 = remaining[i + 1]

            s1 = team_score(t1)
            s2 = team_score(t2)

            em_diff = teams[t1]["net"] - teams[t2]["net"]
            combined_diff = (s1 - s2) + 0.08 * em_diff

            prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

            winner = t1 if random.random() < prob else t2

            predicted[winner] = round_num
            next_round.append(winner)

        remaining = next_round
        round_num += 1

    if remaining:
        predicted[remaining[0]] = min(round_num,6)

    return predicted


# -----------------------------
# Monte Carlo weight learning
# -----------------------------

def score_bracket(predicted, actual):
    """Score/Compare a predicted bracket with the actual results"""
    score = 0
    for team in predicted:
        pred_round = predicted[team]
        actual_round = actual.get(team,0)
        for r in range(1,8):
            if pred_round >= r and actual_round >= r:
                score += 2 ** (r-1)

    return score

def monte_carlo_weight_learning(teams, actual_results, n_simulations = 10000, top_fraction = 0.1, brackets_per_weight = 50):
    history = []

    for _ in range(n_simulations):
        weights = {
            'off': random.uniform(0, 1),
            'def': random.uniform(0, 1),
            'pace': random.uniform(0, 1),
            'sos': random.uniform(0, 1),
            'kenpom': 1.0
        }

        total_score = 0

        for _ in range(brackets_per_weight):
            predicted = simulate_bracket(teams, weights)
            total_score += score_bracket(predicted, actual_results)

        avg_score = total_score / brackets_per_weight

        history.append((avg_score, weights))

    history.sort(reverse=True, key=lambda x: x[0])

    top_n = int(len(history) * top_fraction)

    top_weights = history[:top_n]

    avg_weights = {s: 0 for s in ['off', 'def', 'pace', 'sos', 'kenpom']}

    for _, w in top_weights:
        for s in avg_weights:
            avg_weights[s] += w[s]

    for s in avg_weights:
        avg_weights[s] /= top_n

    avg_weights['kenpom'] = max(avg_weights.values()) + 0.1

    return avg_weights

# -----------------------------
# Simulate multiple brackets
# -----------------------------

def simulate_multiple_brackets(teams, weights, seeds, n_brackets=5000):
    """Generate multiple brackets and return round probabilities."""
    all_brackets = []
    for _ in range(n_brackets):
        bracket = simulate_bracket(teams, weights, seeds)
        all_brackets.append(bracket)

    round_counts = {team: defaultdict(int) for team in teams}

    for bracket in all_brackets:
        for team, rnd in bracket.items():
            rnd = min(rnd, 6)
            round_counts[team][rnd] += 1

    # Convert counts to probabilities
    round_probs = {}
    for team in round_counts:
        round_probs[team] = {rnd: count / n_brackets for rnd, count in round_counts[team].items()}

    return all_brackets,round_probs

# ------------------------------------------------
# Sampling distribution of predictions
# ------------------------------------------------

def sampling_mean_round(brackets):
    team_rounds = defaultdict(list)

    for bracket in brackets:
        for team, rnd in bracket.items():
            team_rounds[team].append(rnd)

    means = {team: round(mean(vals)) for team, vals in team_rounds.items()}

    return means

# -----------------------------
# Main workflow
# -----------------------------

if __name__ == "__main__":
    # 1. Load historical seasons
    data_folder = "data"

    historical_data = load_multiple_seasons(data_folder)

    hist_teams = {}
    hist_results = {}

    for year in historical_data:

        if "stats" in historical_data[year] and "results" in historical_data[year]:
            stats = normalize_team_names(historical_data[year]["stats"])
            results = normalize_team_names(historical_data[year]["results"])

            for team in stats:
                hist_teams[f"{team}_{year}"] = stats[team]

            for teams in results:
                hist_results[f"{team}_{year}"] = results[team]

    # ===============================
    #  Load seed data
    # ===============================

    seed_file = "data/bracket_pool.csv"
    seeds = load_seeds(seed_file)

    print("Learning optimal weights...")

    best_weights = monte_carlo_weight_learning(hist_teams, hist_results)

    print("Learned weights:", best_weights)

    # ===============================
    # Load current season stats
    # ===============================

    current_file = "data/2026.r_KP.csv"

    current_teams = load_team_stats(current_file)

    current_teams = normalize_team_names(current_teams)

    fill_missing_stats(current_teams)
    invert_defensive_efficiency(current_teams)
    normalize_team_stats(current_teams)
    add_kenpom_score(current_teams)

    # keep only tournament teams

    current_teams = {t: current_teams[t] for t in seeds if t in current_teams}

    print("\nRunning simulations...")

    brackets, probs = simulate_multiple_brackets(current_teams, best_weights, seeds, n_brackets=5000)

    mean_rounds = sampling_mean_round(brackets)

    print("\n=== Team Round Probabilities ===")

    round_labels = [1, 2, 3, 4, 5, 6]

    # Header
    print(f"{'Team':20} {'R32':>6} {'S16':>6} {'E8':>6} {'F4':>6} {'CG':>6} {'Champ':>6}")
    print("-" * 60)

    # Compute reach probabilities for each team
    team_rows = []

    for team in probs:

        row = []

        for rnd in round_labels:
            # reach probability = sum of making this round or further
            prob = sum(probs[team].get(r, 0) for r in range(rnd, 7))
            row.append(prob)

        team_rows.append((team, row))

    # Sort by championship probability (last column)
    team_rows.sort(key=lambda x: x[1][-1], reverse=True)

    # Print rows
    for team, row in team_rows:
        print(f"{team:20} "
              f"{row[0]:6.2%} "
              f"{row[1]:6.2%} "
              f"{row[2]:6.2%} "
              f"{row[3]:6.2%} "
              f"{row[4]:6.2%} "
              f"{row[5]:6.2%}")




