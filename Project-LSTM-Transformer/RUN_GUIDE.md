# How to Rerun the LSTM vs. Transformer Project

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923

This guide explains how to rerun the code from scratch and reproduce every result, figure and table in the report. I tested these exact steps on a clean copy of the project, in a new Python environment. That run is summarised in section 6.

---

## 1. What you need

| Requirement | Details |
|---|---|
| Operating system | Windows 10/11, macOS or Linux. Tested on Windows 11. |
| Python | **3.12** (the version I used and tested). Another version may not have these exact package versions available. |
| Hardware | Any modern laptop. **No GPU needed**: everything runs on the CPU. |
| Disk space | About 2 GB for the virtual environment (mostly TensorFlow) |
| Internet | Needed once, to install the packages. **The dataset is included** in `data/sms_spam.tsv`, so nothing else is downloaded. |
| Time | About 2 minutes to install, then about 6 minutes for the full run |

## 2. Get the code

Either **unzip the code package** `Shailesh_Dwivedi_700767923_LSTM_Transformer_Code.zip`, or **clone the repository**:

```
git clone https://github.com/shaileshdwivedi0603/UCM-NN.git
cd UCM-NN/Project-LSTM-Transformer
```

> **Windows: the project folder path must be 71 characters or shorter**, for example `C:\NN\LSTM_Transformer_Project` (30 characters). TensorFlow installs a file whose path inside the project is 188 characters long, and Windows normally limits a full path to 260. With a longer folder path, `pip install` fails with *"No such file or directory"* or *"The filename or extension is too long"*. Unzipping into a subfolder of Downloads is usually too long. I hit this myself while testing: a 72-character folder failed.

The folder contains:

| File | Purpose |
|---|---|
| `LSTM_vs_Transformer_Spam.ipynb` | The notebook with all the tasks. It is saved with all its outputs, so you can read the results without running anything. |
| `LSTM_vs_Transformer_Spam.py` | The same code as a plain Python script |
| `data/sms_spam.tsv` | The SMS Spam Collection dataset (5,574 messages) |
| `requirements.txt` | The exact package versions I used |
| `check_results.py` | Compares a rerun's results with the numbers in the report |
| `outputs/` | The figures and `results.json` from my run. A rerun overwrites them. |

## 3. Set up the Python environment

Open a terminal **in the project folder** (the one that contains `LSTM_vs_Transformer_Spam.ipynb`).

**Windows (PowerShell or Command Prompt):**

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

After activation, the prompt starts with `(.venv)`. The install took under 2 minutes in my test.

## 4. Run the code

Run everything **from the project folder**, because the code reads `data/sms_spam.tsv` and writes to `outputs/` using paths relative to it. Choose **one** of the three options. They all run the same code and produce the same files in `outputs/`.

### Option A: Jupyter, in the browser (recommended for looking at results)

```
jupyter notebook LSTM_vs_Transformer_Spam.ipynb
```

In the browser, choose **Kernel → Restart Kernel and Run All Cells** (in VS Code: **Run All**). Every output appears under its cell.

### Option B: run the notebook without opening it

```
jupyter nbconvert --to notebook --execute LSTM_vs_Transformer_Spam.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

This runs every cell and saves the results back into the notebook. It prints nothing until it finishes. `timeout=-1` stops it from giving up on the longer training cells.

### Option C: plain Python script

**Windows:**

```
set MPLBACKEND=Agg
python LSTM_vs_Transformer_Spam.py
```

**macOS / Linux:**

```
MPLBACKEND=Agg python LSTM_vs_Transformer_Spam.py
```

`MPLBACKEND=Agg` saves every figure to `outputs/` without opening a window for each one. (Without it, the script pauses at each figure until you close its window.) In PowerShell, use `$env:MPLBACKEND = "Agg"` instead of `set`.

### What happens during the run

Ten models are trained in total, all on the same data split.

| Notebook part | What runs | Time (measured) |
|---|---|---|
| Setup | loads the libraries and sets the random seed to 42 | seconds |
| Task 1 | loads the dataset, removes duplicates, splits, tokenizes and pads | seconds |
| Task 2 | trains and evaluates the LSTM (10 epochs) | about 30 seconds |
| Task 3 | trains and evaluates the Transformer (10 epochs) | about 30-40 seconds |
| Task 4 | comparison table and plots, error analysis, new example messages | seconds |
| Section 5 (experiment) | retrains both models with class weights | about 1 minute |
| Section 6 (robustness, attention) | retrains both models with seeds 1, 2 and 3; draws the attention heatmap | about 3 minutes |
| Section 7 | final comparison table, saves `outputs/results.json` | seconds |

## 5. What the run produces

All files go into `outputs/`:

| File | Report section |
|---|---|
| `class_counts.png` | §2 Labels and data |
| `message_lengths.png` | §2 Tokenization and padding |
| `comparison_metrics.png` | §4.1 |
| `lstm_confusion.png`, `transformer_confusion.png` | §4.2 |
| `comparison_curves.png` | §4.3 |
| `lstm_curves.png`, `transformer_curves.png` | Appendix A.5 |
| `attention_heatmap.png` | §4.6 |
| `results.json` | every number in the report's tables |

## 6. Check the results against the report

After the run, from the same folder:

```
python check_results.py
```

It prints each model's test accuracy, precision, recall, F1, missed spam and false alarms from the rerun next to the values in the report, for the two main models and the class-weighting experiment.

**Will the numbers match exactly?** Often, but not always. The code fixes the random seed before every model, but TensorFlow's multi-threaded CPU arithmetic can add up numbers in a slightly different order from run to run, and on a different computer or library version. Those tiny differences can grow during training.

**My clean rerun** (fresh environment, same laptop):

| Model | Accuracy | Precision | Recall | F1 | Missed spam | False alarms | Same as report? |
|---|---|---|---|---|---|---|---|
| LSTM | 97.29% | 0.867 | 0.929 | 0.897 | 7 | 14 | **identical** |
| Transformer | 97.94% | 0.918 | 0.918 | 0.918 | 8 | 8 | **identical** |
| Transformer + class weights | 98.20% | 0.929 | 0.929 | 0.929 | 7 | 7 | **identical** |
| LSTM + class weights | 97.29% | 0.860 | 0.939 | 0.898 | 6 | 15 | different (report: 96.65%, F1 0.876, 20 false alarms) |

- **The main comparison reproduced exactly.** Both main models gave the same accuracy, precision, recall, F1 and confusion matrices as the report, with the best validation loss at the same epochs (3 and 5). The Transformer had the higher F1 again.
- **The 3-seed robustness check agreed:** mean F1 0.910 ± 0.002 for the LSTM (report: 0.910 ± 0.002) and 0.923 ± 0.011 for the Transformer (report: 0.921 ± 0.013).
- **One experiment run changed.** The LSTM with class weights again caught one more spam message (6 missed instead of 7), but this time it raised 15 false alarms instead of 20, so its F1 was 0.898 instead of 0.876. The experiment's conclusion still holds, because class weighting had only a small effect. But the size of the LSTM's precision cost varies from run to run: 1 extra false alarm in this run, compared with 6 in the report.
- **Training times differ the most:** 29.9 s for the LSTM and 39.4 s for the Transformer in this run, against 27.1 s and 24.7 s in the report. They depend on what else the computer is doing. This is why the report treats training speed as a tie.

When TensorFlow starts, it prints a note that its **oneDNN** CPU optimisations "may produce slightly different numerical results due to floating-point round-off errors". This is the source of these differences. Setting the environment variable `TF_ENABLE_ONEDNN_OPTS=0` before running turns these optimisations off, which makes runs more repeatable but usually slower.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails with *"No such file or directory"* or *"The filename or extension is too long"* (Windows) | The folder path is too long (see section 2). Move the project to a short path such as `C:\NN\LSTM_Transformer_Project`, delete `.venv`, and repeat section 3. Alternatively, enable long paths in Windows. |
| `.venv\Scripts\activate` fails with *"running scripts is disabled on this system"* (PowerShell) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Or use Command Prompt instead of PowerShell. |
| `No matching distribution found for tensorflow==2.21.0` | Your Python version isn't supported by this TensorFlow release. Install Python 3.12 and create the virtual environment with it (on Windows: `py -3.12 -m venv .venv`). |
| `FileNotFoundError` for `data\sms_spam.tsv` | The code was started from another folder. Open the terminal (or Jupyter) in the project folder and run it again. |
| `jupyter: command not found` / not recognised | The virtual environment isn't active. Activate it again (section 3). |
| The run seems stuck | Sections 5 and 6 retrain 8 models without printing each epoch, which takes about 4 minutes. With Option B, nothing is printed until the end. |
| The script stops at each figure | Set `MPLBACKEND=Agg` before running (Option C). |
| `check_results.py` says `outputs/results.json not found` | The run didn't reach the end, or `check_results.py` was started from another folder. Run it from the project folder after a complete run. |
| Results differ slightly from the report | Expected. See section 6. |
