"""Compare a rerun's outputs/results.json with the numbers in the report.

Run it after the notebook (or LSTM_vs_Transformer_Spam.py) has finished:

    python check_results.py
"""
import json
import sys

# Test-set results from the run used in the report (REPORT.md sections 4.1 and 4.4)
REPORTED = {
    "LSTM": {"accuracy": 0.9729, "precision": 0.8667, "recall": 0.9286, "f1": 0.8966, "missed": 7, "false_alarms": 14},
    "Transformer": {"accuracy": 0.9794, "precision": 0.9184, "recall": 0.9184, "f1": 0.9184, "missed": 8, "false_alarms": 8},
    "LSTM_class_weight": {"accuracy": 0.9665, "precision": 0.8214, "recall": 0.9388, "f1": 0.8762,
                          "missed": 6, "false_alarms": 20},
    "Transformer_class_weight": {"accuracy": 0.9820, "precision": 0.9286, "recall": 0.9286, "f1": 0.9286,
                                 "missed": 7, "false_alarms": 7},
}

try:
    with open("outputs/results.json") as f:
        results = json.load(f)
except FileNotFoundError:
    sys.exit("outputs/results.json not found. Run the notebook first, from this folder.")

print(f"{'Model':<29}{'':<8}{'Accuracy':>10}{'Precision':>11}{'Recall':>8}{'F1':>8}{'Missed spam':>13}{'False alarms':>14}")
for key, rep in REPORTED.items():
    row = results[key]
    cm = row["confusion_matrix"]  # [[TN, FP], [FN, TP]], spam = 1
    rerun = {"accuracy": row["accuracy"], "precision": row["precision"], "recall": row["recall"], "f1": row["f1"],
             "missed": cm[1][0], "false_alarms": cm[0][1]}
    name = key.replace("_class_weight", " + class weights")
    for label, vals in (("report", rep), ("rerun", rerun)):
        print(f"{name if label == 'report' else '':<29}{label:<8}{vals['accuracy']:>10.2%}{vals['precision']:>11.3f}"
              f"{vals['recall']:>8.3f}{vals['f1']:>8.3f}{vals['missed']:>13}{vals['false_alarms']:>14}")

better = max(("LSTM", "Transformer"), key=lambda m: results[m]["f1"])
print(f"\nHigher test F1 in this run: {better} (report: Transformer)")
print("Small differences are normal: training on a CPU isn't perfectly deterministic.")
