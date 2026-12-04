# CNN and RNN Project

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

In this project I apply a **CNN** to image classification (Fashion-MNIST) and **recurrent models** (SimpleRNN, LSTM, GRU) to text sentiment classification (IMDB). For each one I evaluate it, run a controlled experiment to improve it, and explain the results.

## Files

| File | What it contains |
|---|---|
| [`CNN_RNN_Project.ipynb`](CNN_RNN_Project.ipynb) | **The notebook**, with both tasks: data loading and exploration, preprocessing, models, training, evaluation, experiments, learning curves, confusion matrices, analysis questions and a summary. It has already been run, so all outputs are visible. |
| [`CNN_RNN_Project.py`](CNN_RNN_Project.py) | The same code as a plain Python script (exported from the notebook), for running or reading without Jupyter |
| [`REPORT.md`](REPORT.md) · [PDF](CNN_RNN_Project_Report.pdf) | **The written report**, with all 8 required sections (Introduction to Conclusion) |
| [`RUN_GUIDE.md`](RUN_GUIDE.md) · [PDF](CNN_RNN_Run_Guide.pdf) | **How to rerun the code** step by step, what each step produces, results of a tested clean rerun, and troubleshooting |
| [`check_results.py`](check_results.py) | Compares a rerun's results with the numbers in the report |
| `outputs/` | All figures, plus `results.json` with every number from the run |
| `requirements.txt` | Python packages needed, at the versions I used |

## Best results

| Component | Dataset | Best model | Test accuracy | F1 |
|---|---|---|---|---|
| Task A: CNN image classification | Fashion-MNIST (10 classes) | CNN + Dropout | **91.91%** | 0.918 (macro) |
| Task B: RNN sequence classification | IMDB (2 classes) | LSTM | **86.30%** | 0.860 |

### Experiments

| Experiment | Variant | Test accuracy | Key observation |
|---|---|---|---|
| CNN: adding dropout | Baseline | 90.81% | overfits after epoch 9 (train/val gap +6.1 pts) |
| | **+ Dropout** | **91.91%** | gap removed (−0.6 pts), validation loss falls all 15 epochs |
| RNN: recurrent cell type | SimpleRNN | 76.76% | unstable validation (drops to 65.8% at epoch 4) |
| | **LSTM** | **86.30%** | most accurate and stable |
| | GRU | 81.48% | best validation epoch was 87.4%, but the final epoch got worse (recall 0.675) |

## Required evidence checklist

| Required item | Where to find it |
|---|---|
| CNN training/validation accuracy curve | `outputs/cnn_curves_baseline.png`, `cnn_curves_dropout.png`, `cnn_curves_comparison.png` |
| CNN training/validation loss curve | same figures (right-hand panel) |
| CNN confusion matrix | `outputs/cnn_confusion_baseline.png`, `cnn_confusion_dropout.png` |
| CNN original-vs-modified comparison | notebook Step 9, REPORT section 6.1 |
| RNN training/validation accuracy curve | `outputs/rnn_curves_simplernn.png`, `rnn_curves_lstm.png`, `rnn_curves_gru.png`, `rnn_curves_comparison.png` |
| RNN training/validation loss curve | same figures (right-hand panel) |
| RNN confusion matrix / class-level evaluation | `outputs/rnn_confusion_best.png`, `rnn_confusion_simplernn.png`, classification reports in the notebook |
| RNN architecture experiment comparison | notebook Step 18, `outputs/rnn_metrics_comparison.png`, REPORT section 6.2 |
| Table of the best result from each part | above, notebook section 3, REPORT section 6.3 |

## How to run

The full step-by-step instructions are in **[RUN_GUIDE.md](RUN_GUIDE.md)**: requirements, setup on Windows and macOS/Linux, three ways to run, what each step produces, how to check a rerun against the report, and troubleshooting. A short version follows.

I used Python 3.12 and TensorFlow 2.21 on Windows (CPU only).

```
cd Project-CNN-RNN
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook CNN_RNN_Project.ipynb
```

Then run all cells. Both datasets are downloaded automatically by Keras. A full run takes **about 18-20 minutes** on my laptop CPU. To run it without opening Jupyter:

```
jupyter nbconvert --to notebook --execute CNN_RNN_Project.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

Or run the plain script. Setting `MPLBACKEND=Agg` saves the figures to `outputs/` without opening a window for each one:

```
set MPLBACKEND=Agg
python CNN_RNN_Project.py
```

Then run `python check_results.py` to compare the new results with the report. They will vary slightly between runs and computers, because training on a CPU isn't perfectly deterministic. A tested clean rerun reached the same conclusions (see section 6 of the run guide).
