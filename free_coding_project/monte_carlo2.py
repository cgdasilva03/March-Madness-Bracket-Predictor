import random
import math
from collections import defaultdict
from statistics import mean

from data_loader import (
    load_multiple_seasons,
    load_team_stats,
    fill_missing_stats,
    invert_defensive_efficiency,
    normalize_team_stats,
)

TEMPERATURE = 4


# ---------------------------------
# Team score from weighted stats
# ---------------------------------

def team_score(team, teams, weights):

    s = teams[team]

    return (
        s["off"] * weights["off"] +
        s["def"] * weights["def"] +
        s["pace"] * weights["pace"] +
        s["sos"] * weights["sos"]
    )


# ---------------------------------
# Simulate bracket
# ---------------------------------

def simulate_bracket(teams, weights, seeds):

    predicted = {team: 0 for team in teams}

    regions = defaultdict(list)

    for team in seeds:
        region = seeds[team]["region"]
        regions[region].append(team)

    final_four = []

    for region in regions:

        region_teams = regions[region]
        remaining = region_teams[:]

        round_num = 1

        while len(remaining) > 1:

            next_round = []

            for i in range(0, len(remaining) - 1, 2):

                t1 = remaining[i]
                t2 = remaining[i+1]

                s1 = team_score(t1, teams, weights)
                s2 = team_score(t2, teams, weights)

                ### NEW: ADJEM IMPROVEMENT
                em_diff = teams[t1]["AdjEM"] - teams[t2]["AdjEM"]

                combined_diff = (s1 - s2) + 0.08 * em_diff

                prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

                winner = t1 if random.random() < prob else t2

                predicted[winner] = round_num

                next_round.append(winner)

            if len(remaining) % 2 == 1:
                next_round.append(remaining[-1])

            remaining = next_round
            round_num += 1

        final_four.append(remaining[0])

    # ---------------------------------
    # Final Four
    # ---------------------------------

    semifinal_winners = []

    for i in range(0, len(final_four), 2):

        t1 = final_four[i]
        t2 = final_four[i+1]

        s1 = team_score(t1, teams, weights)
        s2 = team_score(t2, teams, weights)

        ### NEW: ADJEM IMPROVEMENT
        em_diff = teams[t1]["AdjEM"] - teams[t2]["AdjEM"]

        combined_diff = (s1 - s2) + 0.08 * em_diff

        prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

        winner = t1 if random.random() < prob else t2

        predicted[winner] = 5

        semifinal_winners.append(winner)

    # ---------------------------------
    # Championship
    # ---------------------------------

    t1, t2 = semifinal_winners

    s1 = team_score(t1, teams, weights)
    s2 = team_score(t2, teams, weights)

    ### NEW: ADJEM IMPROVEMENT
    em_diff = teams[t1]["AdjEM"] - teams[t2]["AdjEM"]

    combined_diff = (s1 - s2) + 0.08 * em_diff

    prob = 1 / (1 + math.exp(-TEMPERATURE * combined_diff))

    champion = t1 if random.random() < prob else t2

    predicted[champion] = 6

    return predicted


# ---------------------------------
# Score predicted bracket
# ---------------------------------

def score_bracket(predicted, actual):

    score = 0

    for team in predicted:

        pred_round = predicted[team]
        actual_round = actual.get(team, 0)

        score += min(pred_round, actual_round)

    return score


# ---------------------------------
# Monte Carlo learning
# ---------------------------------

def monte_carlo_weight_learning(teams, actual_results, seeds,
                                n_simulations=5000):

    weight_history = []

    for _ in range(n_simulations):

        weights = {
            "off": random.uniform(0,1),
            "def": random.uniform(0,1),
            "pace": random.uniform(0,1),
            "sos": random.uniform(0,1)
        }

        predicted = simulate_bracket(teams, weights, seeds)

        score = score_bracket(predicted, actual_results)

        weight_history.append((score, weights))

    weight_history.sort(reverse=True, key=lambda x: x[0])

    top = weight_history[:500]

    avg = {"off":0,"def":0,"pace":0,"sos":0}

    for _, w in top:

        for k in avg:
            avg[k] += w[k]

    for k in avg:
        avg[k] /= len(top)

    return avg


# ---------------------------------
# Simulate many brackets
# ---------------------------------

def simulate_multiple_brackets(teams, weights, seeds, n_brackets=5000):

    brackets = []

    round_counts = {team: defaultdict(int) for team in teams}

    for _ in range(n_brackets):

        bracket = simulate_bracket(teams, weights, seeds)

        brackets.append(bracket)

        for team, r in bracket.items():
            round_counts[team][r] += 1

    probabilities = {}

    for team in round_counts:

        probabilities[team] = {}

        for r in round_counts[team]:

            probabilities[team][r] = round_counts[team][r] / n_brackets

    return brackets, probabilities


# ---------------------------------
# MAIN PROGRAM
# ---------------------------------

if __name__ == "__main__":

    data_folder = "data"

    historical_data = load_multiple_seasons(data_folder)

    hist_teams = {}
    hist_results = {}
    hist_seeds = {}

    for year in historical_data:

        if "stats" in historical_data[year] and "results" in historical_data[year]:

            hist_teams.update(historical_data[year]["stats"])
            hist_results.update(historical_data[year]["results"])

    print("Learning optimal weights...")

    best_weights = monte_carlo_weight_learning(
        hist_teams,
        hist_results,
        hist_seeds
    )

    print("Best weights:", best_weights)