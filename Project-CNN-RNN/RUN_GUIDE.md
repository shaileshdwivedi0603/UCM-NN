# How to Rerun the CNN and RNN Project

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923

This guide explains how to rerun the code from scratch and reproduce every result, figure and table in the report. I tested these exact steps on a clean copy of the code package, in a new Python environment, with the datasets downloaded fresh. That run is summarised in section 6.

---

## 1. What you need

| Requirement | Details |
|---|---|
| Operating system | Windows 10/11, macOS or Linux. Tested on Windows 11. |
| Python | **3.12** (the version I used and tested). Another version may not have these exact package versions available. |
| Hardware | Any modern laptop. **No GPU needed**: everything runs on the CPU. |
| Disk space | About 2 GB for the virtual environment (mostly TensorFlow) |
| Internet | Needed once, to install the packages and to download the two datasets (about 50 MB) |
| Time | About 2 minutes to install, then about 20 minutes for the full run |

## 2. Get the code

Either **unzip the code package** `Shailesh_Dwivedi_700767923_CNN_RNN_Code.zip`, or **clone the repository**:

```
git clone https://github.com/shaileshdwivedi0603/UCM-NN.git
cd UCM-NN/Project-CNN-RNN
```

> **Windows: the project folder path must be 71 characters or shorter**, for example `C:\NN\CNN_RNN_Project` (21 characters). TensorFlow installs a file whose path inside the project is 188 characters long, and Windows normally limits a full path to 260. With a longer folder path, `pip install` fails with *"The filename or extension is too long"* or *"No such file or directory"*. Unzipping into a subfolder of Downloads is usually too long. (I hit this myself while testing.)

The folder contains:

| File | Purpose |
|---|---|
| `CNN_RNN_Project.ipynb` | The notebook with both tasks. It is saved with all its outputs, so you can read the results without running anything. |
| `CNN_RNN_Project.py` | The same code as a plain Python script |
| `requirements.txt` | The exact package versions I used |
| `check_results.py` | Compares a rerun's results with the numbers in the report |
| `outputs/` | The figures and `results.json` from my run. A rerun overwrites them. |

## 3. Set up the Python environment

Open a terminal **in the project folder** (the one that contains `CNN_RNN_Project.ipynb`).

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

Choose **one** of the three options. They all run the same code and produce the same files in `outputs/`.

### Option A: Jupyter, in the browser (recommended for looking at results)

```
jupyter notebook CNN_RNN_Project.ipynb
```

In the browser, choose **Kernel → Restart Kernel and Run All Cells** (in VS Code: **Run All**). Every output appears under its cell.

### Option B: run the notebook without opening it

```
jupyter nbconvert --to notebook --execute CNN_RNN_Project.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

This runs every cell and saves the results back into the notebook. It prints nothing until it finishes. `timeout=-1` stops it from giving up on the long training cells.

### Option C: plain Python script

**Windows:**

```
set MPLBACKEND=Agg
python CNN_RNN_Project.py
```

**macOS / Linux:**

```
MPLBACKEND=Agg python CNN_RNN_Project.py
```

`MPLBACKEND=Agg` saves every figure to `outputs/` without opening a window for each one. (Without it, the script pauses at each figure until you close its window.) In PowerShell, use `$env:MPLBACKEND = "Agg"` instead of `set`.

### What happens during the run

| Part | What runs | Time (measured) |
|---|---|---|
| Setup | loads the libraries and sets the random seed to 42 | seconds |
| Task A, Steps 1-3 | downloads and prepares Fashion-MNIST (first run only: about 30 MB) | under a minute |
| Task A, Steps 4-7 | trains and evaluates the baseline CNN (15 epochs) | about 4 minutes |
| Task A, Steps 8-9 | trains and evaluates the CNN with dropout (15 epochs), compares the two | about 5 minutes |
| Task B, Steps 10-12 | downloads and prepares IMDB (first run only: about 20 MB) | under a minute |
| Task B, Steps 13-18 | trains and evaluates SimpleRNN, LSTM and GRU (5 epochs each), compares them | about 10 minutes |
| Summary | prints the best-result table and saves `outputs/results.json` | seconds |

Keras stores the downloaded datasets in `~/.keras/datasets` (on Windows, `C:\Users\<you>\.keras\datasets`), so later runs don't download them again.

## 5. What the run produces

All files go into `outputs/`:

| File | Report section |
|---|---|
| `cnn_class_distribution.png`, `cnn_sample_images.png` | §2 Fashion-MNIST |
| `rnn_data_distribution.png` | §2 IMDB |
| `cnn_feature_maps.png` | §3 CNN Method |
| `cnn_curves_baseline.png`, `cnn_curves_dropout.png`, `cnn_curves_comparison.png` | §6.1, Appendix A.1 |
| `cnn_confusion_baseline.png`, `cnn_confusion_dropout.png` | §6.1, Appendix A.2 |
| `rnn_curves_simplernn.png`, `rnn_curves_lstm.png`, `rnn_curves_gru.png`, `rnn_curves_comparison.png` | §6.2, Appendix A.1 |
| `rnn_metrics_comparison.png` | §6.2 |
| `rnn_confusion_best.png`, `rnn_confusion_simplernn.png` | §6.2, Appendix A.2 |
| `results.json` | every number in the report's tables |

## 6. Check the results against the report

After the run, from the same folder:

```
python check_results.py
```

It prints each model's test accuracy and F1 from the rerun next to the values in the report.

**Will the numbers match exactly?** Close, but not always to the last digit. The code fixes the random seed (42) before every model, but TensorFlow's multi-threaded CPU arithmetic can add up numbers in a slightly different order from run to run, and on a different computer or library version. Those tiny differences can grow during training.

**My clean rerun** (fresh environment, datasets downloaded again, same laptop):

| Model | Test accuracy (report) | Test accuracy (rerun) | Difference | F1 (report) | F1 (rerun) |
|---|---|---|---|---|---|
| Baseline CNN | 90.81% | 90.56% | −0.25 pts | 0.906 | 0.904 |
| CNN + Dropout | **91.91%** | **91.79%** | −0.12 pts | 0.918 | 0.917 |
| SimpleRNN | 76.76% | 80.09% | +3.33 pts | 0.775 | 0.799 |
| LSTM | **86.30%** | **86.40%** | +0.10 pts | 0.860 | 0.861 |
| GRU | 81.48% | 80.36% | −1.12 pts | 0.785 | 0.767 |

**Every conclusion in the report held in the rerun:**
- **CNN + Dropout** beat the baseline again (91.79% vs 90.56%). The baseline overfit again: its validation loss was lowest at epoch 9 and it ended with a 6.4-point train/validation gap. With dropout, the gap disappeared again (−0.4 points).
- The **LSTM** was the best recurrent model again, at 86.40%, with almost the same precision (0.879) and recall (0.844).
- The **GRU** showed the same pattern again: high precision (0.945) but low recall (0.645), because its last epoch was again a weak one.
- The **SimpleRNN** changed the most. It scored 80.09% instead of 76.76%, and this time its validation accuracy didn't collapse at epoch 4. That run-to-run variation is itself a sign of the instability discussed in the report. It was still well behind the LSTM.

The CNN and LSTM results came within about a quarter of a percentage point of the report. When TensorFlow starts, it prints a note that its **oneDNN** CPU optimisations "may produce slightly different numerical results due to floating-point round-off errors". This is the source of these differences. Setting the environment variable `TF_ENABLE_ONEDNN_OPTS=0` before running turns these optimisations off, which makes runs more repeatable but usually slower. The training times also vary a lot between runs: they depend on what else the computer is doing, so treat them as rough.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails with *"The filename or extension is too long"* or *"No such file or directory"* (Windows) | The folder path is too long (see section 2). Move the project to a short path such as `C:\NN\CNN_RNN_Project`, delete `.venv`, and repeat section 3. Alternatively, enable long paths in Windows. |
| `.venv\Scripts\activate` fails with *"running scripts is disabled on this system"* (PowerShell) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Or use Command Prompt instead of PowerShell. |
| `No matching distribution found for tensorflow==2.21.0` | Your Python version isn't supported by this TensorFlow release. Install Python 3.12 and create the virtual environment with it (on Windows: `py -3.12 -m venv .venv`). |
| The dataset download fails (for example an SSL or proxy error) | Check the internet connection and try again. On a network that blocks the download, copy `fashion-mnist/`, `imdb.npz` and `imdb_word_index.json` from another computer's `~/.keras/datasets` folder. |
| `jupyter: command not found` / not recognised | The virtual environment isn't active. Activate it again (section 3). |
| The run seems stuck | Training is slow on a CPU. With Option A, each epoch prints a line as it finishes. With Option B, nothing is printed until the end. |
| The script stops at each figure | Set `MPLBACKEND=Agg` before running (Option C). |
| `check_results.py` says `outputs/results.json not found` | The run didn't reach the end, or `check_results.py` was started from another folder. Run it from the project folder after a complete run. |
| Results differ slightly from the report | Expected. See section 6. |
