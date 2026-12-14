"""Longitudinal metrics against independent judgments, not future actions as features."""

from collections import defaultdict

from .metrics import distribution, ranking, ratio, summarize


class Trajectories:
    def __init__(self):
        self.first_gain = {}
        self.judged = set()
        self.adapted = {}
        self.changed = set()
        self.by_age = defaultdict(list)
        self.last_age = {}

    def add(self, actor, history, ids, grades, limit, reference):
        result = {}
        for name, ordering in reference.get("baselines", {}).items():
            if grades is None:
                raise ValueError("baseline comparisons require independent judgments")
            score = ranking(ordering, grades, limit)["ndcg"]
            actual = ranking(ids, grades, limit)["ndcg"]
            result[f"{name}_ndcg"] = score
            if actual is not None:
                result[f"gain_over_{name}"] = actual - score
                if name == "nonpersonalized":
                    self.judged.add(actor)
                    if history and actual > score:
                        self.first_gain.setdefault(actor, history)
        change = reference.get("shift")
        if change:
            series = actor, change["id"]
            age = history - change["at_interaction"]
            if age < 0 or age < self.last_age.get(series, 0):
                raise ValueError("invalid preference shift chronology")
            self.last_age[series] = age
            self.changed.add(series)
            for label in ("new", "stale", "retained"):
                relevant = set(change.get(label, []))
                if grades is None or relevant - set(grades):
                    raise ValueError("shift annotations require eligible judged items")
                result[label + "_recall"] = ratio(
                    len(relevant & set(ids)), len(relevant)
                )
            if result["new_recall"]:
                self.adapted.setdefault(series, age)
            self.by_age[age].append(result)
        return result

    def report(self):
        return {
            "interactions_to_first_personalization_gain": distribution(
                list(self.first_gain.values())
            ),
            "users_with_gain_fraction": ratio(len(self.first_gain), len(self.judged)),
            "interactions_to_new_preference_hit": distribution(
                list(self.adapted.values())
            ),
            "adapted_fraction": ratio(len(self.adapted), len(self.changed)),
            "by_interactions_since_shift": {
                str(age): summarize(rows) for age, rows in self.by_age.items()
            },
        }
