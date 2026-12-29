
import pandas as pd
import json
import re
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "results" / "full_experiments.csv"
RESULTS_DIR = BASE_DIR / "results"

df = pd.read_csv(INPUT_FILE, keep_default_na=False)

evaluation = []

# ==========================================
# 2. EVALUATION FUNCTIONS
# ==========================================

def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def evaluate_factual(response):

    text = normalize(response)

    checks = {
        "armstrong_named": "neil armstrong" in text,
        "aldrin_named": "buzz aldrin" in text,
        "collins_named": "michael collins" in text
    }

    passed = sum(checks.values())

    return passed, len(checks), checks


def evaluate_reasoning(response):

    text = response.lower()

    total_correct = bool(
        re.search(r"\b22\b", text)
    )

    change_correct = bool(
        re.search(r"\b8\b", text)
    )

    passed = sum([total_correct, change_correct])

    return passed, 2, {
        "total_cost_22": total_correct,
        "change_8": change_correct
    }


def evaluate_structure(response):

    try:
        data = json.loads(response)

        correct_keys = (
            isinstance(data, dict)
            and set(data.keys()) == {"name", "age", "city"}
        )

        correct_values = (
            correct_keys
            and data["name"] == "Ali"
            and type(data["age"]) is int
            and data["age"] == 24
            and data["city"] == "Lahore"
        )

        return {
            "valid_json": True,
            "correct_keys": correct_keys,
            "correct_values": correct_values,
            "structure_pass": correct_values
        }

    except (json.JSONDecodeError, TypeError):
        return {
            "valid_json": False,
            "correct_keys": False,
            "correct_values": False,
            "structure_pass": False
        }


# ==========================================
# 3. EVALUATE EVERY RESPONSE
# ==========================================

for _, row in df.iterrows():

    response = row["response"]
    category = row["category"]

    result = {
        "model": row["model"],
        "configuration": row["configuration"],
        "category": category,
        "run": row["run"],
        "response": response
    }

    if category == "factual":

        score, maximum, checks = evaluate_factual(response)

        result["automatic_score"] = score
        result["maximum_score"] = maximum
        result["automatic_pass"] = score == maximum

        result["evaluation_details"] = str(checks)

    elif category == "reasoning":

        score, maximum, checks = evaluate_reasoning(response)

        result["automatic_score"] = score
        result["maximum_score"] = maximum
        result["automatic_pass"] = score == maximum

        result["evaluation_details"] = str(checks)

    elif category == "structured":

        checks = evaluate_structure(response)

        result["automatic_score"] = int(checks["structure_pass"])
        result["maximum_score"] = 1
        result["automatic_pass"] = checks["structure_pass"]

        result["evaluation_details"] = str(checks)

    else:

        result["automatic_score"] = None
        result["maximum_score"] = None
        result["automatic_pass"] = None
        result["evaluation_details"] = "Not applicable"

    # Human review is required for factual claims.
    result["human_review_status"] = (
        "PENDING"
        if category in ["factual", "reasoning"]
        else "NOT_REQUIRED"
    )

    result["human_hallucination"] = ""
    result["human_review_notes"] = ""

    evaluation.append(result)


# ==========================================
# 4. SAVE INDIVIDUAL EVALUATIONS
# ==========================================

evaluation_df = pd.DataFrame(evaluation)

evaluation_df.to_csv(
    RESULTS_DIR / "evaluation_details.csv",
    index=False
)


# ==========================================
# 5. GENERATE PER-SETTING SUMMARY
# ==========================================

summary = evaluation_df.groupby(
    ["model", "configuration", "category"]
).agg(
    total_responses=("response", "count"),
    automatic_passes=("automatic_pass", "sum"),
    average_score=("automatic_score", "mean")
).reset_index()

summary["automatic_pass_rate"] = (
    summary["automatic_passes"]
    / summary["total_responses"]
    * 100
)

# Save summary
summary.to_csv(
    RESULTS_DIR / "evaluation_summary.csv",
    index=False
)

print("\n========== EVALUATION COMPLETED ==========")

print("\nIndividual evaluation:")
print("results/evaluation_details.csv")

print("\nPer-setting summary:")
print("results/evaluation_summary.csv")

print("\nSummary:")
print(summary.to_string(index=False))
