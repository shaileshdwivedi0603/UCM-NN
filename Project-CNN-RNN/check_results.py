"""Compare a rerun's outputs/results.json with the numbers in the report.

Run it after the notebook (or CNN_RNN_Project.py) has finished:

    python check_results.py
"""
import json
import sys

# Test-set results from the run used in the report (REPORT.md sections 6.1 and 6.2)
REPORTED = {
    ("cnn", "Baseline CNN"): {"test_acc": 0.9081, "f1": 0.906},
    ("cnn", "CNN + Dropout"): {"test_acc": 0.9191, "f1": 0.918},
    ("rnn", "SimpleRNN"): {"test_acc": 0.7676, "f1": 0.775},
    ("rnn", "LSTM"): {"test_acc": 0.8630, "f1": 0.860},
    ("rnn", "GRU"): {"test_acc": 0.8148, "f1": 0.785},
}

try:
    with open("outputs/results.json") as f:
        results = json.load(f)
except FileNotFoundError:
    sys.exit("outputs/results.json not found. Run the notebook first, from this folder.")

print(f"{'Model':<15}{'Test acc (report)':>19}{'Test acc (rerun)':>18}{'Diff':>8}"
      f"{'F1 (report)':>13}{'F1 (rerun)':>12}{'Diff':>8}")
for (part, model), rep in REPORTED.items():
    row = results[part][model]
    # the CNN is scored with macro F1 over 10 classes, the RNN with binary F1
    f1 = row["macro_f1"] if part == "cnn" else row["f1"]
    # round before printing, and + 0.0 turns -0.0 into 0.0
    acc_diff = round((row["test_acc"] - rep["test_acc"]) * 100, 2) + 0.0
    f1_diff = round(f1 - rep["f1"], 3) + 0.0
    print(f"{model:<15}{rep['test_acc']:>19.2%}{row['test_acc']:>18.2%}{acc_diff:>+7.2f}pt"
          f"{rep['f1']:>13.3f}{f1:>12.3f}{f1_diff:>+8.3f}")

print(f"\nBest CNN: {results['summary']['best_cnn']} (report: CNN + Dropout)")
print(f"Best RNN: {results['summary']['best_rnn']} (report: LSTM)")
print("\nSmall differences are normal: training on a CPU isn't perfectly deterministic.")
