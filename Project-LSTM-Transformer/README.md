# LSTM vs. Transformer: SMS Spam Detection

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

I built two small deep-learning models, an **LSTM** and a **Transformer**, to classify SMS messages as **spam** or **ham**. Both use exactly the same data and test split, and I compare them to answer the question: *which works better for spam detection?*

## Files

| File | What it contains |
|---|---|
| [`LSTM_vs_Transformer_Spam.ipynb`](LSTM_vs_Transformer_Spam.ipynb) | **The notebook**: data loading and preparation, the LSTM model, the Transformer model, training, evaluation metrics, confusion matrices, accuracy and loss plots, the experiment, the final comparison and answers. It has already been run, so all outputs are visible. |
| [`LSTM_vs_Transformer_Spam.py`](LSTM_vs_Transformer_Spam.py) | The same code as a plain Python script (exported from the notebook), for running or reading without Jupyter |
| [`REPORT.md`](REPORT.md) · [PDF](LSTM_Transformer_Project_Report.pdf) | **The project report**: Introduction, Dataset & Preprocessing, Models, Results, Conclusion, plus an appendix that maps every task and deliverable to where it is answered |
| [`RUN_GUIDE.md`](RUN_GUIDE.md) · [PDF](LSTM_Transformer_Run_Guide.pdf) | **How to rerun the code** step by step, what each step produces, results of a tested clean rerun, and troubleshooting |
| [`check_results.py`](check_results.py) | Compares a rerun's results with the numbers in the report |
| `data/sms_spam.tsv` | The SMS Spam Collection dataset (5,574 messages) |
| `outputs/` | All figures, plus `results.json` with every number from the run |
| `requirements.txt` | Python packages needed, at the versions I used |

## Results (test set: 776 messages, 98 of them spam)

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|---|---|---|---|---|---|
| LSTM | 97.29% | 0.8667 | **0.9286** | 0.8966 | 27.1 s |
| **Transformer** | **97.94%** | **0.9184** | 0.9184 | **0.9184** | **24.7 s** |

- **Winner: the Transformer, by a small margin.** It caught almost as much spam (90 vs 91), but raised far fewer false alarms (8 vs 14 real messages flagged), and it stayed ahead on average over 3 extra seeds (F1 0.921 vs 0.910).
- **Training speed:** effectively a tie, at about 25 s for 10 epochs each. Which model was faster changed between runs.
- **Overfitting:** both models reached 100% training accuracy, but the LSTM's validation curves were much less stable.
- **Experiment (class weights for the 12.6% spam imbalance):** only a small effect. Each model caught one more spam message, and for the LSTM it cost 6 more false alarms.

## Deliverables checklist

| Required | Where |
|---|---|
| Dataset loading and preparation | notebook Task 1: examples, class counts, label encoding, tokenization, padding, split, data shapes |
| LSTM model | notebook Task 2: Embedding → LSTM(64) → Dropout(0.5) → Dense(sigmoid) |
| Transformer model | notebook Task 3: Embedding + positional encoding → 1 encoder block (2 heads) → pooling → Dense(sigmoid) |
| Training code | shared `train_model()` function, with identical settings for both models |
| Evaluation metrics and confusion matrices | notebook Task 4; `outputs/lstm_confusion.png`, `outputs/transformer_confusion.png` |
| Accuracy and loss plots | `outputs/lstm_curves.png`, `outputs/transformer_curves.png`, `outputs/comparison_curves.png` |
| One easy experiment | notebook section 5: class weighting (plus a 3-seed robustness check in section 6) |
| Final comparison | notebook section 7: the comparison table and answers to all 6 questions |

## How to run

The full step-by-step instructions are in **[RUN_GUIDE.md](RUN_GUIDE.md)**: requirements, setup on Windows and macOS/Linux, three ways to run, what each step produces, how to check a rerun against the report, and troubleshooting. A short version follows. On Windows, keep the project folder path to 71 characters or fewer (for example `C:\NN\LSTM_Transformer_Project`), or `pip install` fails on a very long TensorFlow file path.

I used Python 3.12 and TensorFlow 2.21 on Windows (CPU only).

```
cd Project-LSTM-Transformer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook LSTM_vs_Transformer_Spam.ipynb
```

Then run all cells. The dataset is included, so nothing needs to be downloaded. A full run, with 10 models trained in total, takes **about 5-6 minutes** on my laptop CPU. To run it without opening Jupyter:

```
jupyter nbconvert --to notebook --execute LSTM_vs_Transformer_Spam.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

Then run `python check_results.py` to compare the new results with the report. A tested clean rerun reproduced both main models exactly; one experiment run (LSTM + class weights) came out slightly differently, because training on a CPU isn't perfectly deterministic (see section 6 of the run guide).

**Dataset source:** SMS Spam Collection, T. A. Almeida and J. M. Gómez Hidalgo, UCI Machine Learning Repository. The copy in `data/` came from a public mirror (`justmarkham/pycon-2016-tutorial`), because UCI's site had an expired security certificate at the time. Its counts are identical to the original.
