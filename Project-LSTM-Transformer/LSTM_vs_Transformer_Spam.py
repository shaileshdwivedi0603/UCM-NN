#!/usr/bin/env python
# coding: utf-8

# # LSTM vs. Transformer: SMS Spam Detection
# 
# **CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**
# 
# - **Name:** Shailesh Dhar Dwivedi
# - **Student ID:** 700767923
# - **Email:** sxd79230@ucmo.edu
# 
# **Goal:** build two small deep-learning models that classify SMS messages as **spam** or **ham** (normal): an **LSTM** and a small **Transformer**. Both use exactly the same data and test split, so they can be compared fairly.
# 
# **Main question:** *which model works better for spam-message classification, LSTM or Transformer?*
# 
# **Contents**
# 0. Setup
# 1. Task 1: load and prepare the text data
# 2. Task 2: LSTM model
# 3. Task 3: Transformer model
# 4. Task 4: evaluate and compare
# 5. Easy experiment: class weighting for the spam imbalance
# 6. Extra: robustness check over 3 random seeds, and what the Transformer attends to
# 7. Final comparison and answers
# 
# The written report is in `REPORT.md`.

# ## 0. Setup

# In[1]:


import os, re, time, json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_fscore_support, accuracy_score)

SEED = 42
tf.keras.utils.set_random_seed(SEED)   # fixes Python, NumPy and TensorFlow seeds
os.makedirs("outputs", exist_ok=True)  # every figure is saved here as well

# Every important number goes in here and is saved to outputs/results.json at the end
results = {}
print("TensorFlow", tf.__version__)


# ---
# ## Task 1: Load and Prepare the Text Data
# 
# ### 1.1 Load the dataset
# 
# The **SMS Spam Collection** (Almeida & Hidalgo, UCI Machine Learning Repository) has 5,574 real SMS messages, each labeled `ham` or `spam`. The file is tab-separated, one message per line: `label <TAB> text`.
# 
# > UCI's website had an expired security certificate when I worked on this, so automatic downloads failed. A copy of the same file (identical counts: 5,574 messages, 4,827 ham, 747 spam) is saved in `data/sms_spam.tsv`, so the notebook runs without needing the internet. It came from a widely used public mirror (`justmarkham/pycon-2016-tutorial` on GitHub).

# In[2]:


DATA_PATH = os.path.join("data", "sms_spam.tsv")

labels_raw, texts = [], []
with open(DATA_PATH, encoding="utf-8") as f:
    for line in f:
        label, text = line.rstrip("\n").split("\t", 1)  # split on the first tab only
        labels_raw.append(label)
        texts.append(text)

print(f"Messages loaded: {len(texts):,}")


# ### 1.2 Example messages

# In[3]:


# A few examples of each class
for wanted in ["ham", "spam"]:
    shown = 0
    for label, text in zip(labels_raw, texts):
        if label == wanted and shown < 4:
            print(f"[{label:>4}] {text[:110]}")
            shown += 1
    print()


# ### 1.3 Class counts, and removing duplicate messages

# In[4]:


n_ham, n_spam = labels_raw.count("ham"), labels_raw.count("spam")
print(f"ham : {n_ham:,} ({n_ham / len(texts) * 100:.1f}%)")
print(f"spam: {n_spam:,} ({n_spam / len(texts) * 100:.1f}%)")

# The dataset has exact duplicate messages (mostly repeated spam templates).
# If I split without removing them, the same message could end up in both the
# training set and the test set, and the model would be tested on messages it
# had already memorised, which makes the test score look better than it is.
# So I keep only the first copy of each message before splitting.
seen, dedup_texts, dedup_labels = set(), [], []
for label, text in zip(labels_raw, texts):
    if text not in seen:
        seen.add(text)
        dedup_texts.append(text)
        dedup_labels.append(label)

n_dup = len(texts) - len(dedup_texts)
d_ham, d_spam = dedup_labels.count("ham"), dedup_labels.count("spam")
print(f"\nExact duplicates removed: {n_dup}")
print(f"After removing duplicates: {len(dedup_texts):,} messages - ham {d_ham:,} ({d_ham/len(dedup_texts)*100:.1f}%), "
      f"spam {d_spam:,} ({d_spam/len(dedup_texts)*100:.1f}%)")

results["dataset"] = {"raw_total": len(texts), "raw_ham": n_ham, "raw_spam": n_spam, "duplicates_removed": n_dup,
                      "total": len(dedup_texts), "ham": d_ham, "spam": d_spam}

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].bar(["ham", "spam"], [n_ham, n_spam], color=["C0", "C3"]); ax[0].set_title("Original dataset")
ax[1].bar(["ham", "spam"], [d_ham, d_spam], color=["C0", "C3"]); ax[1].set_title("After removing duplicates")
for a, vals in zip(ax, [[n_ham, n_spam], [d_ham, d_spam]]):
    a.set_ylabel("Messages")
    for i, v in enumerate(vals):
        a.text(i, v, f"{v:,}", ha="center", va="bottom")
fig.tight_layout(); fig.savefig("outputs/class_counts.png", dpi=120); plt.show()


# The data is **imbalanced**: only about 1 message in 8 is spam. A model that always predicted "ham" would already be about 87% accurate while catching zero spam. So **accuracy alone is misleading** here, and the most important metrics are **precision, recall and F1 for the spam class**.
# 
# ### 1.4 Converting the labels to numbers

# In[5]:


# ham = 0, spam = 1, so "positive" means spam in every metric below
y_all = np.array([1 if l == "spam" else 0 for l in dedup_labels])
X_text = np.array(dedup_texts)
print("First 10 labels:", dedup_labels[:10])
print("As numbers:     ", y_all[:10].tolist())


# ### 1.5 Train / validation / test split
# 
# I split the data **before** tokenizing, so that the vocabulary is built from the training messages only, with no information leaking from the test set. The split is **stratified**, so each part keeps the same spam percentage:
# 
# - **70% training:** used to fit the models
# - **15% validation:** used for the learning curves and to check overfitting
# - **15% test:** used once at the end; **both models use this same test set**

# In[6]:


X_train_txt, X_temp_txt, y_train, y_temp = train_test_split(
    X_text, y_all, test_size=0.30, stratify=y_all, random_state=SEED)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_temp_txt, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

for name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{name:<10} {len(y):>5,} messages   ham {np.sum(y == 0):>5,}   spam {np.sum(y == 1):>4,} ({y.mean() * 100:.1f}%)")

results["split"] = {name: {"total": int(len(y)), "ham": int(np.sum(y == 0)), "spam": int(np.sum(y == 1))}
                    for name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]}


# ### 1.6 Tokenizing and converting to integer sequences
# 
# I use Keras' `TextVectorization` layer:
# 1. **Standardise:** lowercase the text and remove punctuation.
# 2. **Split** on whitespace into word tokens.
# 3. **Build a vocabulary** from the *training* messages, giving each word an integer id ordered by frequency. Id **0** is reserved for padding and id **1** for out-of-vocabulary words (`[UNK]`), which covers words that only appear in the validation or test messages.
# 4. **Map** every message to its sequence of ids.

# In[7]:


vectorizer = layers.TextVectorization(max_tokens=10_000, output_mode="int")
vectorizer.adapt(X_train_txt)  # vocabulary from the training messages only
vocab = vectorizer.get_vocabulary()
VOCAB_SIZE = len(vocab)
print(f"Vocabulary size: {VOCAB_SIZE:,} (including 0 = padding and 1 = [UNK])")
print("Most frequent tokens:", vocab[2:22])

# Message lengths in tokens (before padding), training set
train_lengths = np.array([len(vectorizer(t).numpy()) for t in X_train_txt])
spam_len = train_lengths[y_train == 1].mean(); ham_len = train_lengths[y_train == 0].mean()
print(f"\nTokens per message: mean {train_lengths.mean():.1f}, median {np.median(train_lengths):.0f}, "
      f"95th pct {np.percentile(train_lengths, 95):.0f}, 99th pct {np.percentile(train_lengths, 99):.0f}, "
      f"max {train_lengths.max()}")
print(f"Average length - spam: {spam_len:.1f} tokens, ham: {ham_len:.1f} tokens")


# ### 1.7 Padding / truncating to the same length
# 
# Neural networks process batches as fixed-size tensors, so every message is turned into exactly **50 tokens**. Shorter messages get zeros added **at the end** and longer ones are cut. 50 covers about 99% of messages completely. Both models are told to **ignore the padding zeros**: the LSTM through `mask_zero=True` in its Embedding layer, and the Transformer through an explicit attention mask and a masked average.

# In[8]:


MAX_LEN = 50
pct_fit = np.mean(train_lengths <= MAX_LEN) * 100

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.hist(train_lengths[y_train == 0], bins=range(0, 100, 2), alpha=0.7, label="ham")
ax.hist(train_lengths[y_train == 1], bins=range(0, 100, 2), alpha=0.7, label="spam")
ax.axvline(MAX_LEN, color="k", linestyle="--", label=f"MAX_LEN = {MAX_LEN}")
ax.set_xlabel("Tokens per message"); ax.set_ylabel("Messages"); ax.set_title("Message length (training set)"); ax.legend()
fig.tight_layout(); fig.savefig("outputs/message_lengths.png", dpi=120); plt.show()

# Integer sequences, all padded or truncated to MAX_LEN. Adapted on the same
# training messages, so it builds exactly the same vocabulary as above.
seq_vectorizer = layers.TextVectorization(max_tokens=10_000, output_mode="int", output_sequence_length=MAX_LEN)
seq_vectorizer.adapt(X_train_txt)
assert seq_vectorizer.get_vocabulary() == vocab  # same word -> id mapping

def to_ids(texts_array):
    return seq_vectorizer(texts_array).numpy()

X_train, X_val, X_test = to_ids(X_train_txt), to_ids(X_val_txt), to_ids(X_test_txt)

print(f"Messages that fit in {MAX_LEN} tokens without truncation: {pct_fit:.1f}%")
print("\nExample:", X_train_txt[0])
print("As ids: ", X_train[0])
print("\nFinal data shapes:")
for name, X, y in [("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)]:
    print(f"  X_{name:<10} {str(X.shape):<12}  y_{name:<10} {y.shape}")

results["preprocessing"] = {"vocab_size": VOCAB_SIZE, "max_len": MAX_LEN, "pct_fit": float(pct_fit),
                            "len_mean": float(train_lengths.mean()), "len_median": float(np.median(train_lengths)),
                            "len_p95": float(np.percentile(train_lengths, 95)), "len_max": int(train_lengths.max()),
                            "spam_len_mean": float(spam_len), "ham_len_mean": float(ham_len),
                            "shapes": {"train": list(X_train.shape), "val": list(X_val.shape), "test": list(X_test.shape)}}


# ### Shared training and evaluation code
# 
# Both models are trained and evaluated by exactly the same functions with the same settings, so the comparison is fair:
# 
# | Setting | Value |
# |---|---|
# | Optimizer | Adam, learning rate 0.001 |
# | Loss | binary cross-entropy |
# | Batch size | 32 |
# | Epochs | 10 |
# | Decision threshold | 0.5 (probability > 0.5 means spam) |

# In[9]:


EPOCHS, BATCH_SIZE, LR = 10, 32, 1e-3
results["settings"] = {"optimizer": "Adam", "learning_rate": LR, "loss": "binary_crossentropy",
                       "batch_size": BATCH_SIZE, "epochs": EPOCHS, "threshold": 0.5}


def train_model(build_fn, seed=SEED, class_weight=None, verbose=2):
    # Builds a fresh model with the given seed, trains it, and times the training
    tf.keras.utils.set_random_seed(seed)
    model = build_fn()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="binary_crossentropy", metrics=["accuracy"])
    start = time.perf_counter()
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
                        batch_size=BATCH_SIZE, class_weight=class_weight, verbose=verbose)
    return model, history.history, time.perf_counter() - start


def evaluate(model, name, train_time, history=None, show=True):
    # Test-set metrics, with spam (1) as the positive class
    prob = model.predict(X_test, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    acc = accuracy_score(y_test, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_test, pred)
    row = {"model": name, "params": int(model.count_params()), "train_time_s": round(train_time, 1),
           "accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1),
           "confusion_matrix": cm.tolist()}
    if history is not None:
        row["history"] = {k: [float(v) for v in vals] for k, vals in history.items()}
        row["best_val_loss_epoch"] = int(np.argmin(history["val_loss"])) + 1
    if show:
        print(f"{name}: accuracy {acc:.4f} | precision {prec:.4f} | recall {rec:.4f} | F1 {f1:.4f} | "
              f"training time {train_time:.1f} s\n")
        print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))
    return row, prob, pred


def plot_history(h, title, filename):
    epochs = range(1, len(h["loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(epochs, h["accuracy"], "o-", label="train"); a1.plot(epochs, h["val_accuracy"], "s--", label="validation")
    a2.plot(epochs, h["loss"], "o-", label="train"); a2.plot(epochs, h["val_loss"], "s--", label="validation")
    a1.set_title("Accuracy"); a2.set_title("Loss")
    for a in (a1, a2):
        a.set_xlabel("Epoch"); a.set_xticks(list(epochs)); a.grid(alpha=0.3); a.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join("outputs", filename), dpi=120); plt.show()


def plot_cm(cm, title, filename):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(np.array(cm), display_labels=["ham", "spam"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title); fig.tight_layout(); fig.savefig(os.path.join("outputs", filename), dpi=120); plt.show()


# ---
# ## Task 2: Simple LSTM Model
# 
# **Architecture:** Embedding → LSTM → Dropout → Dense (sigmoid)
# 
# | Layer | Details | Purpose |
# |---|---|---|
# | Embedding | vocabulary → 64-d vectors, `mask_zero=True` | turns word ids into learned word vectors and marks the padding so the LSTM skips it |
# | LSTM | 64 units | reads the message **one word at a time, left to right**, updating its hidden and cell state; the final state summarises the message |
# | Dropout | 0.5 | randomly zeroes half the features during training to reduce overfitting |
# | Dense | 1 unit, sigmoid | probability that the message is spam |

# In[10]:


def build_lstm():
    return tf.keras.Sequential([
        layers.Input(shape=(MAX_LEN,), dtype="int32"),
        layers.Embedding(VOCAB_SIZE, 64, mask_zero=True),
        layers.LSTM(64),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="LSTM")

build_lstm().summary()


# In[11]:


lstm_model, lstm_hist, lstm_time = train_model(build_lstm)
lstm_row, lstm_prob, lstm_pred = evaluate(lstm_model, "LSTM", lstm_time, lstm_hist)


# In[12]:


plot_history(lstm_hist, "LSTM - training vs validation", "lstm_curves.png")
plot_cm(lstm_row["confusion_matrix"], "LSTM - confusion matrix (test)", "lstm_confusion.png")


# ---
# ## Task 3: Small Transformer Model
# 
# **Architecture:** Embedding + Positional Encoding → Multi-Head Attention → Feed-Forward → Pooling → Dense (sigmoid)
# 
# | Part | Details | Purpose |
# |---|---|---|
# | Embedding | vocabulary → 64-d vectors | word ids → learned word vectors |
# | Positional encoding | fixed sine/cosine values (from "Attention Is All You Need") added to the embeddings | self-attention has no built-in sense of word order, so this tells the model each word's position |
# | **Encoder block (1)** | Multi-head self-attention (**2 heads**, 32 dimensions each) → add & layer-norm → feed-forward (Dense 64 ReLU → Dense 64) → add & layer-norm, with dropout 0.1 | every word looks at **every other word at the same time** and updates its vector based on context |
# | Masked average pooling | average over the real (non-padding) tokens | turns the 50 token vectors into one message vector |
# | Dropout | 0.3 | regularisation |
# | Dense | 1 unit, sigmoid | probability that the message is spam |
# 
# An **attention mask** stops any word from attending to the padding positions, so padding doesn't affect the result.

# In[13]:


class PaddingMask(layers.Layer):
    # True for real tokens, False for padding (id 0)
    def call(self, token_ids):
        return tf.not_equal(token_ids, 0)


class PositionalEncoding(layers.Layer):
    # Adds the fixed sinusoidal position signal to the embeddings:
    #   PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    #   PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    # Each position gets a unique pattern, and nearby positions get similar ones.
    def __init__(self, max_len, dim, **kwargs):
        super().__init__(**kwargs)
        pos = np.arange(max_len)[:, None]
        i = np.arange(dim)[None, :]
        angles = pos / np.power(10000, (2 * (i // 2)) / dim)
        pe = np.zeros((max_len, dim), dtype="float32")
        pe[:, 0::2] = np.sin(angles[:, 0::2])
        pe[:, 1::2] = np.cos(angles[:, 1::2])
        self.pe = tf.constant(pe[np.newaxis])  # shape (1, max_len, dim)

    def call(self, x):
        return x + self.pe[:, :tf.shape(x)[1], :]


class TransformerEncoderBlock(layers.Layer):
    # One standard encoder block: self-attention and a feed-forward network, each
    # wrapped in a residual connection and layer normalisation
    def __init__(self, dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim // num_heads)
        self.ffn = tf.keras.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(dim)])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)

    def call(self, x, pad_mask, training=False):
        # attention_mask shape (batch, 1, seq): every query can only attend to the real tokens
        attn_mask = pad_mask[:, tf.newaxis, :]
        attn_out = self.mha(x, x, attention_mask=attn_mask, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))  # residual + norm
        ffn_out = self.ffn(x)
        return self.norm2(x + self.drop2(ffn_out, training=training))  # residual + norm


class MaskedAveragePooling(layers.Layer):
    # Average of the token vectors, ignoring padding positions
    def call(self, x, pad_mask):
        m = tf.cast(pad_mask, x.dtype)[:, :, tf.newaxis]
        return tf.reduce_sum(x * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)


EMBED_DIM, NUM_HEADS, FF_DIM = 64, 2, 64

def build_transformer():
    inputs = layers.Input(shape=(MAX_LEN,), dtype="int32")
    pad_mask = PaddingMask(name="padding_mask")(inputs)
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, name="token_embedding")(inputs)
    x = PositionalEncoding(MAX_LEN, EMBED_DIM, name="positional_encoding")(x)
    x = TransformerEncoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, name="encoder_block")(x, pad_mask)
    x = MaskedAveragePooling(name="masked_avg_pool")(x, pad_mask)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="Transformer")

build_transformer().summary()


# In[14]:


trf_model, trf_hist, trf_time = train_model(build_transformer)
trf_row, trf_prob, trf_pred = evaluate(trf_model, "Transformer", trf_time, trf_hist)


# In[15]:


plot_history(trf_hist, "Transformer - training vs validation", "transformer_curves.png")
plot_cm(trf_row["confusion_matrix"], "Transformer - confusion matrix (test)", "transformer_confusion.png")


# ---
# ## Task 4: Evaluate and Compare the Models

# In[16]:


results["LSTM"], results["Transformer"] = lstm_row, trf_row

print(f"{'Model':<12}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1-Score':>10}{'Train time':>12}{'Params':>10}")
for r in [lstm_row, trf_row]:
    print(f"{r['model']:<12}{r['accuracy']:>10.4f}{r['precision']:>11.4f}{r['recall']:>9.4f}{r['f1']:>10.4f}"
          f"{r['train_time_s']:>10.1f} s{r['params']:>10,}")

# Both models' curves on the same axes
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for i, (name, h) in enumerate([("LSTM", lstm_hist), ("Transformer", trf_hist)]):
    ep = range(1, EPOCHS + 1)
    a1.plot(ep, h["accuracy"], f"C{i}-", label=f"{name} train"); a1.plot(ep, h["val_accuracy"], f"C{i}--", label=f"{name} val")
    a2.plot(ep, h["loss"], f"C{i}-", label=f"{name} train"); a2.plot(ep, h["val_loss"], f"C{i}--", label=f"{name} val")
a1.set_title("Accuracy"); a2.set_title("Loss")
for a in (a1, a2):
    a.set_xlabel("Epoch"); a.set_xticks(list(range(1, EPOCHS + 1))); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("LSTM vs Transformer - training and validation"); fig.tight_layout()
fig.savefig("outputs/comparison_curves.png", dpi=120); plt.show()

# Test metrics side by side
fig, ax = plt.subplots(figsize=(8, 4))
keys = ["accuracy", "precision", "recall", "f1"]
for i, r in enumerate([lstm_row, trf_row]):
    bars = ax.bar(np.arange(4) + (i - 0.5) * 0.36, [r[k] for k in keys], 0.36, label=r["model"])
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
ax.set_ylim(0.7, 1.02); ax.set_title("Test-set metrics (spam = positive class)"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("outputs/comparison_metrics.png", dpi=120); plt.show()


# ### Which messages did each model get wrong?

# In[17]:


def show_errors(pred, prob, name, n=6):
    fn = np.where((y_test == 1) & (pred == 0))[0]  # spam that got through
    fp = np.where((y_test == 0) & (pred == 1))[0]  # real messages flagged as spam
    print(f"--- {name}: {len(fn)} missed spam (false negatives), {len(fp)} ham flagged as spam (false positives)")
    for i in fn[:n]:
        print(f"  MISSED SPAM  p={prob[i]:.2f}  {X_test_txt[i][:100]}")
    for i in fp[:n]:
        print(f"  FALSE ALARM  p={prob[i]:.2f}  {X_test_txt[i][:100]}")
    print()
    return set(fn.tolist()), set(fp.tolist())

lstm_fn, lstm_fp = show_errors(lstm_pred, lstm_prob, "LSTM")
trf_fn, trf_fp = show_errors(trf_pred, trf_prob, "Transformer")
print(f"Missed spam shared by both models: {len(lstm_fn & trf_fn)}  |  "
      f"only LSTM: {len(lstm_fn - trf_fn)}  |  only Transformer: {len(trf_fn - lstm_fn)}")
results["error_overlap"] = {"fn_both": len(lstm_fn & trf_fn), "fn_only_lstm": len(lstm_fn - trf_fn),
                            "fn_only_transformer": len(trf_fn - lstm_fn),
                            "fp_both": len(lstm_fp & trf_fp)}


# ### Trying both models on new messages

# In[18]:


new_messages = [
    "Congratulations! You won a free prize. Call now.",          # the example from the project description
    "URGENT! Your mobile number has been selected for a 2000 cash reward. Text CLAIM to 81010",
    "Hey, are we still meeting for lunch at 1pm?",
    "Can you send me the notes from today's class please",
    "Free entry! Reply WIN to get your free ringtone now",
    "I'll call you when I get home, love you",
]
X_new = to_ids(np.array(new_messages))
p_lstm = lstm_model.predict(X_new, verbose=0).ravel()
p_trf = trf_model.predict(X_new, verbose=0).ravel()
print(f"{'LSTM':>12}{'Transformer':>13}   message")
for m, a, b in zip(new_messages, p_lstm, p_trf):
    tag = lambda p: f"{'spam' if p > 0.5 else 'ham'} {p:.2f}"
    print(f"{tag(a):>12}{tag(b):>13}   {m}")


# ---
# ## 5. Easy Experiment: Class Weighting for the Spam Imbalance
# 
# **Why:** only about 12% of training messages are spam, so during training the models see far more ham. They can lower the loss just by leaning towards "ham", which costs **spam recall** (spam that gets through).
# 
# **What changes:** only one thing. Each training example's loss is weighted by `class_weight = n_total / (2 × n_class)`, so each spam error counts about 7× as much as a ham error (weights 3.96 vs 0.57). Everything else (architecture, data, seed, epochs, learning rate) stays the same, for both models.
# 
# **Hypothesis:** spam **recall goes up**, possibly with a small drop in **precision** (a few more false alarms).

# In[19]:


n0, n1 = np.sum(y_train == 0), np.sum(y_train == 1)
CLASS_WEIGHT = {0: len(y_train) / (2 * n0), 1: len(y_train) / (2 * n1)}
print(f"Class weights: ham = {CLASS_WEIGHT[0]:.3f}, spam = {CLASS_WEIGHT[1]:.3f}\n")
results["class_weight"] = {str(k): float(v) for k, v in CLASS_WEIGHT.items()}

exp_rows = {}
for name, build in [("LSTM", build_lstm), ("Transformer", build_transformer)]:
    m, h, t = train_model(build, class_weight=CLASS_WEIGHT, verbose=0)
    row, _, _ = evaluate(m, f"{name} + class weights", t, h, show=False)
    exp_rows[name] = row
    results[f"{name}_class_weight"] = row

print(f"{'Model':<28}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'Missed spam':>13}{'False alarms':>14}")
for base, name in [(lstm_row, "LSTM"), (trf_row, "Transformer")]:
    for r in [base, exp_rows[name]]:
        cm = np.array(r["confusion_matrix"])
        print(f"{r['model']:<28}{r['accuracy']:>10.4f}{r['precision']:>11.4f}{r['recall']:>9.4f}{r['f1']:>8.4f}"
              f"{cm[1, 0]:>13}{cm[0, 1]:>14}")


# ---
# ## 6. Extra: Robustness Check and Attention
# 
# ### 6.1 Are the differences real? Repeating the training with 3 different seeds
# 
# The test set has only about 100 spam messages, so one model catching **two or three more** of them can change the recall by a couple of points. To check whether the comparison holds up, I retrain both models with 3 different random seeds (same data and split) and report the mean ± standard deviation.

# In[20]:


SEEDS = [1, 2, 3]
seed_runs = {"LSTM": [], "Transformer": []}
for name, build in [("LSTM", build_lstm), ("Transformer", build_transformer)]:
    for s in SEEDS:
        m, h, t = train_model(build, seed=s, verbose=0)
        row, _, _ = evaluate(m, name, t, show=False)
        seed_runs[name].append(row)

print(f"{'Model':<12}" + "".join(f"{k:>20}" for k in ["Accuracy", "Precision", "Recall", "F1", "Train time (s)"]))
robust = {}
for name, runs in seed_runs.items():
    stats = {}
    line = f"{name:<12}"
    for k in ["accuracy", "precision", "recall", "f1", "train_time_s"]:
        vals = np.array([r[k] for r in runs])
        stats[k] = {"mean": float(vals.mean()), "std": float(vals.std()), "values": vals.tolist()}
        line += f"{vals.mean():>13.4f} ± {vals.std():.4f}" if k != "train_time_s" else f"{vals.mean():>14.1f} ± {vals.std():.1f}"
    robust[name] = stats
    print(line)
results["robustness"] = robust


# ### 6.2 What does the Transformer pay attention to?
# 
# This is the main difference from the LSTM: instead of reading word by word, **each word looks directly at every other word** in the message and decides how much each one matters. Below are the attention weights of the trained model's 2 heads for one spam message from the test set. Row *i* shows how much word *i* attends to each word (each row adds up to 1).

# In[21]:


def attention_for(text):
    # Run the trained Transformer's layers by hand up to the attention layer and
    # ask MultiHeadAttention to return its attention scores
    ids = to_ids(np.array([text]))
    n = int(np.sum(ids != 0))
    pad_mask = ids != 0
    x = trf_model.get_layer("token_embedding")(ids)
    x = trf_model.get_layer("positional_encoding")(x)
    block = trf_model.get_layer("encoder_block")
    _, scores = block.mha(x, x, attention_mask=pad_mask[:, np.newaxis, :], return_attention_scores=True)
    tokens = [vocab[i] for i in ids[0][:n]]
    return tokens, scores.numpy()[0, :, :n, :n]  # (heads, n, n)

# Pick a medium-length spam message from the test set (8-16 tokens, so the
# heatmap stays readable), preferring one the Transformer classified correctly
candidates = [i for i in range(len(y_test)) if y_test[i] == 1 and 8 <= np.sum(X_test[i] != 0) <= 16]
correct = [i for i in candidates if trf_pred[i] == 1]
idx = (correct or candidates)[0]
tokens, att = attention_for(X_test_txt[idx])
print("Message:", X_test_txt[idx])

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for h in range(2):
    im = axes[h].imshow(att[h], cmap="viridis")
    axes[h].set_xticks(range(len(tokens))); axes[h].set_xticklabels(tokens, rotation=90)
    axes[h].set_yticks(range(len(tokens))); axes[h].set_yticklabels(tokens)
    axes[h].set_title(f"Head {h + 1}")
    axes[h].set_xlabel("attends to (key)"); axes[h].set_ylabel("word (query)")
fig.colorbar(im, ax=axes, shrink=0.7)
fig.suptitle("Transformer self-attention weights for one spam message")
fig.savefig("outputs/attention_heatmap.png", dpi=120, bbox_inches="tight"); plt.show()

# Which words get the most attention overall (averaged over queries and heads)
received = att.mean(axis=(0, 1))
print("Words receiving the most attention:", [tokens[i] for i in np.argsort(received)[::-1][:5]])


# ---
# ## 7. Final Comparison and Answers

# In[22]:


print("FINAL COMPARISON (same test set, seed 42, spam = positive class)\n")
print(f"| Model | Accuracy | Precision | Recall | F1-Score | Training Time |")
print(f"|---|---|---|---|---|---|")
for r in [lstm_row, trf_row]:
    print(f"| {r['model']} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['train_time_s']:.1f} s |")

with open("outputs/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nAll results saved to outputs/results.json")


# ### Answers to the comparison questions
# 
# | Model | Accuracy | Precision | Recall | F1-Score | Training Time |
# |---|---|---|---|---|---|
# | LSTM | 97.29% | 0.8667 | 0.9286 | 0.8966 | 27.1 s |
# | Transformer | **97.94%** | **0.9184** | 0.9184 | **0.9184** | **24.7 s** |
# 
# *(Same 776-message test set with 98 spam; seed 42; spam is the positive class. Over 3 more seeds: LSTM F1 0.910 ± 0.002, Transformer F1 0.921 ± 0.013.)*
# 
# **1. Which model achieved better test performance?** The **Transformer**, by a small margin. It had higher accuracy (97.94% vs 97.29%) and F1 (0.918 vs 0.897), and it stayed ahead on average over three more seeds (accuracy 98.0% vs 97.8%, F1 0.921 vs 0.910). The gap is only about one F1 point, though, and the seed runs overlap: the Transformer's worst seed (F1 0.909) was slightly below the LSTM's best (0.912). So it's a slight, consistent-on-average advantage, not a big win.
# 
# **2. Which model trained faster?** **Neither in any meaningful way.** In the main run the Transformer took 24.7 s and the LSTM 27.1 s for 10 epochs, but over the three extra seeds the order flipped (LSTM 24.2 ± 0.3 s vs Transformer 26.4 ± 1.8 s). Both take about 2.5 s per epoch. SMS messages are short (median 12 tokens), so the LSTM's 50 step-by-step updates are cheap, and the masking lets it skip the padding. The Transformer's big speed advantage, processing all positions in parallel, only really shows up with long sequences and on GPUs.
# 
# **3. Did either model overfit?** **Yes, both, but the LSTM more.** Both models reached **100% training accuracy by epoch 8**, with training loss near 0.0005, so both memorised the training set. The **LSTM's** validation loss was lowest at **epoch 3 (0.079)**, then jumped around up to 0.20, and its validation accuracy swung between 93.7% and 97.8%. The **Transformer's** validation loss was lowest at **epoch 5 (0.057)** and then crept up only slightly (to 0.081), while its validation accuracy stayed steady at 97.3-98.5%. The test scores are still high because the overfitting is mild and dropout limits it, but **early stopping** at the best validation epoch would be the obvious next step for both.
# 
# **4. Which model detected spam more effectively?** They caught almost exactly the same amount of spam: **91 of 98 for the LSTM vs 90 of 98 for the Transformer** (recall 0.929 vs 0.918; averaged over 3 seeds, 0.898 vs 0.908). The difference is in **false alarms**: the LSTM flagged **14 genuine messages** as spam, compared with **8** for the Transformer, so the Transformer's precision was much higher (0.918 vs 0.867). Overall, the **Transformer detected spam more effectively**, because it caught nearly as much spam while blocking far fewer real messages, which gave it the higher F1. Both models missed the same hardest cases (4 shared misses): adult-content spam written in a casual, chatty style with no typical spam words, links or phone numbers.
# 
# **5. What is the main difference between LSTM and Transformer?** The **LSTM uses recurrence**. It reads the message **one word at a time, in order**, and squeezes everything it has read into a hidden state (and cell state) that it passes from step to step, so information about early words has to survive many updates. The **Transformer uses self-attention**. It looks at **all the words at once**, and every word directly computes how relevant every other word is (query·key scores → softmax → a weighted mix of values). Word order comes from positional encodings instead of the order of processing. This gives the Transformer direct connections between any two words and lets it run in parallel, whereas the LSTM's processing is sequential by nature. The attention heatmap above shows this: in "You have 1 new message. Please call [number]", every word attends most strongly to **"call"** and the **phone number**, which is exactly the spam signal.
# 
# **6. Which model would you choose and why?** I would choose the **Transformer**:
# - it had slightly higher accuracy and F1, both in the main run and on average over 3 seeds;
# - it raised **far fewer false alarms** (8 vs 14), which matters a lot for a spam filter, because hiding a real message from a friend or a bank is worse than letting an occasional spam through;
# - its validation curves were **much more stable** and it overfit less;
# - it costs **the same to train** and has a similar number of parameters (521k vs 529k);
# - its attention weights can be inspected to see *why* a message was flagged.
# 
# The LSTM is still a very reasonable choice. It was more consistent across seeds and slightly ahead on recall in the main run, and for short texts like these the two are close. The **class-weighting experiment** didn't change this picture. It added only one extra caught spam message for each model, and for the LSTM it cost 6 more false alarms. So with about 12.6% spam, the imbalance wasn't severe enough to need special handling.
