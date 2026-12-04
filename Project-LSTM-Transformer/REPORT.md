# LSTM vs. Transformer: SMS Spam Detection (Project Report)

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

All code and outputs are in `LSTM_vs_Transformer_Spam.ipynb`. Every number in this report comes from `outputs/results.json`, which the notebook writes when it runs.

---

## 1. Introduction

SMS spam means unwanted messages sent in bulk: fake prize notifications, premium-rate "call now" offers, phishing links and adult-content adverts. Spam filtering is a **binary text-classification** problem: given a short message, predict **spam (1)** or **ham (0, a normal message)**. It's harder than it sounds:
- **SMS messages are very short** (a median of 12 words), and they're full of slang, abbreviations and typos ("u", "ur", "2nite", "txt").
- **The classes are imbalanced**: only about 1 message in 8 is spam, so a filter that never flags anything is already 87% "accurate".
- **The two kinds of mistakes have different costs.** Missed spam is annoying, but a **false alarm hides a real message** from a friend or a bank, which is usually worse. So precision matters as much as recall.

This project builds two small deep-learning classifiers on the same data and compares them:
- an **LSTM**, which reads a message word by word and keeps a memory of what it has read (**recurrence**);
- a **Transformer** encoder, which lets every word look at every other word at once (**self-attention**).

**Main question:** which one works better for spam detection?

---

## 2. Dataset and Preprocessing

### Labels and data

The **SMS Spam Collection** (UCI Machine Learning Repository) has **5,574 English SMS messages**, each labeled `ham` or `spam`. UCI's website had an expired security certificate during this project, so an identical copy from a well-known public mirror is included in the repository as `data/sms_spam.tsv`. Its counts match exactly: 4,827 ham and 747 spam.

| Label | Meaning | Number (original) | After removing duplicates |
|---|---|---|---|
| ham → **0** | normal message | 4,827 (86.6%) | 4,518 (87.4%) |
| spam → **1** | spam message | 747 (13.4%) | 653 (12.6%) |
| **total** | | 5,574 | **5,171** |

![Class counts](outputs/class_counts.png)

**Removing duplicates:** the dataset has **403 exact duplicate messages**, mostly repeated spam templates. If they're left in, the same message can end up in both the training and the test set, and the model gets "tested" on messages it has already memorised, which inflates the scores. I kept only the first copy of each message **before** splitting.

### Data split

The data was split **before** tokenization, so the vocabulary is learned from training messages only. The split is **stratified**, so every part keeps the same spam ratio. **Both models use exactly the same three sets.**

| Set | Messages | Ham | Spam | Used for |
|---|---|---|---|---|
| Training (70%) | 3,619 | 3,162 | 457 | fitting the models |
| Validation (15%) | 776 | 678 | 98 | learning curves, checking overfitting |
| Test (15%) | 776 | 678 | 98 | the final comparison, used once |

### Tokenization and padding

1. **Tokenization:** Keras `TextVectorization` lowercases each message, removes punctuation and splits it into words.
2. **Vocabulary:** built from the training set, giving **7,745 tokens**. Id 0 is reserved for padding and id 1 for unknown words (`[UNK]`), and the other ids are ordered by frequency ("i", "to", "you", "a", "the", "u", …). Words that don't appear in the training messages, such as most phone numbers, become `[UNK]`.
3. **Integer sequences:** each message becomes a list of word ids. For example, the first training message, "I think we're going to finn's now, come", becomes `[2, 85, 151, 70, 3, 6031, 24, 62, 0, 0, …]` ("i" = 2 is the most frequent word, and the zeros are padding).
4. **Padding/truncation:** every message is padded with zeros at the end, or cut, to **50 tokens**. Messages average **15.2 tokens** (median 12, 95th percentile 32, maximum 171), and **99.1% fit in 50 tokens** without any truncation. Spam messages are longer than ham, at 23.4 vs 14.1 tokens on average. Both models are set up to **ignore the padding**.

![Message lengths](outputs/message_lengths.png)

**Final shapes:** X_train (3619, 50), X_val (776, 50), X_test (776, 50), and labels of shape (n,).

---

## 3. Models

Both models were trained with exactly the same settings: **Adam (learning rate 0.001), binary cross-entropy, batch size 32, 10 epochs, seed 42**, and a decision threshold of 0.5. Both have a 64-dimensional embedding and about the same size (around 520-530k parameters, most of which are in the embedding table).

### LSTM (528,769 parameters)

```
Embedding(7,745 → 64, mask_zero=True) → LSTM(64) → Dropout(0.5) → Dense(1, sigmoid)
```

The embedding turns each word id into a learned 64-number vector. `mask_zero=True` tells the LSTM to skip the padding positions. The **LSTM** reads the words **one at a time, left to right**. At each step its gates decide what to forget, what new information to store in the cell state, and what to output, so its final hidden state is a summary of the whole message. **Dropout (0.5)** reduces overfitting, and the **sigmoid** output gives the probability of spam.

### Transformer (520,961 parameters)

```
Embedding(7,745 → 64) + sinusoidal positional encoding
→ 1 encoder block: Multi-Head Self-Attention (2 heads × 32 dims) → Add & LayerNorm
                    → Feed-Forward (Dense 64 ReLU → Dense 64) → Add & LayerNorm      (dropout 0.1)
→ masked average pooling → Dropout(0.3) → Dense(1, sigmoid)
```

- **Positional encoding:** self-attention by itself has no sense of word order, so fixed sine and cosine signals (as in the original Transformer paper) are added to the embeddings to give each position a unique pattern.
- **Multi-head self-attention:** every word creates a **query**, a **key** and a **value**. Each word's query is compared with every word's key, softmax turns the scores into attention weights, and the word's new vector is the weighted sum of all the values. With **2 heads**, the model can attend to two different kinds of relationships at the same time. An **attention mask** stops any word from attending to padding.
- **Feed-forward, residual connections and layer normalisation** refine each word's vector and keep training stable.
- **Masked average pooling** averages the word vectors (ignoring padding) into a single message vector for the sigmoid classifier.

**The key difference:** the LSTM processes words **sequentially** and has to carry everything in one hidden state. The Transformer connects **every pair of words directly** in a single step, in parallel.

---

## 4. Results

### 4.1 Comparison table (test set, 776 messages including 98 spam, spam = positive class)

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|---|---|---|---|---|---|
| LSTM | 97.29% | 0.8667 | **0.9286** | 0.8966 | 27.1 s |
| **Transformer** | **97.94%** | **0.9184** | 0.9184 | **0.9184** | **24.7 s** |

![Metric comparison](outputs/comparison_metrics.png)

### 4.2 Confusion matrices

| | LSTM | Transformer |
|---|---|---|
| Ham correctly kept (true negatives) | 664 | **670** |
| **Ham wrongly flagged as spam** (false positives) | 14 | **8** |
| **Spam missed** (false negatives) | **7** | 8 |
| Spam caught (true positives) | **91** | 90 |

<p float="left">
<img src="outputs/lstm_confusion.png" width="45%">
<img src="outputs/transformer_confusion.png" width="45%">
</p>

### 4.3 Training and validation curves

![Comparison curves](outputs/comparison_curves.png)

The individual plots are in `outputs/lstm_curves.png` and `outputs/transformer_curves.png`.

| | LSTM | Transformer |
|---|---|---|
| Training accuracy at epoch 10 | 100.0% (reached at epoch 8) | 100.0% (reached at epoch 8) |
| Best validation loss | 0.079 at epoch 3 | **0.057 at epoch 5** |
| Validation loss at epoch 10 | 0.122 | **0.081** |
| Validation accuracy range, epochs 2-10 | 93.7% - 97.8% (unstable) | **97.3% - 98.5% (stable)** |

### 4.4 Easy experiment: class weighting

To handle the imbalance (12.6% spam), both models were retrained with **class weights** (ham 0.57, spam 3.96), so that each spam error counts about 7× as much as a ham error in the loss. Nothing else changed.

| Model | Accuracy | Precision | Recall | F1 | Missed spam | False alarms |
|---|---|---|---|---|---|---|
| LSTM | 97.29% | 0.867 | 0.929 | 0.897 | 7 | 14 |
| LSTM + class weights | 96.65% | 0.821 | 0.939 | 0.876 | 6 | 20 |
| Transformer | 97.94% | 0.918 | 0.918 | 0.918 | 8 | 8 |
| Transformer + class weights | **98.20%** | **0.929** | **0.929** | **0.929** | 7 | 7 |

**Result:** class weighting had only a **small effect**. Each model caught **one more** spam message (recall up by 1 point). For the LSTM this cost **6 more false alarms** and a lower F1. The Transformer improved very slightly overall (one fewer miss and one fewer false alarm). The hypothesis that recall would go up was confirmed, but only just. Both models already catch about 92% of spam without weights, so at 12.6% spam the imbalance isn't strong enough to need special handling.

### 4.5 Robustness check: 3 more random seeds

With only 98 spam messages in the test set, a single message changes recall by 1 point. So both models were retrained with seeds 1, 2 and 3:

| Model | Accuracy | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|
| LSTM | 97.77% ± 0.06 | 0.923 ± 0.011 | 0.898 ± 0.008 | 0.910 ± 0.002 | 24.2 ± 0.3 s |
| Transformer | **98.02% ± 0.32** | **0.935 ± 0.025** | **0.908 ± 0.022** | **0.921 ± 0.013** | 26.4 ± 1.8 s |

The Transformer stays slightly ahead **on average** on every quality metric. Its runs vary more, though, and its worst seed (F1 0.909) is just below the LSTM's best (0.912). Training times are essentially the same.

### 4.6 Error analysis and attention

- **Missed spam:** 4 spam messages were missed by **both** models, 3 only by the LSTM and 4 only by the Transformer. The shared misses are mostly **adult-content spam written in a casual, chatty style** (for example "Hi its LUCY Hubby at meetins all day Fri & I will B alone at hotel U fancy cumin over? Pls leave msg"). They contain none of the usual spam clues ("free", "win", "claim", a phone number or a link), so they look like a normal personal text.
- **False alarms:** genuine messages that *look* like spam. Examples are a real bank security notice ("SIB never asks for sensitive information like Passwords, ATM…") and long messages full of unusual symbols. Both models flagged 4 of the same genuine messages.
- **New messages:** both models correctly classified the example from the project description, "Congratulations! You won a free prize. Call now.", as spam (probability 1.00), along with two other made-up spam messages. All three made-up normal messages were classified as ham.
- **Attention:** for the test message "You have 1 new message. Please call 08715205273", both attention heads focus mainly on **"call"** and the **phone number** (shown as `[UNK]`), which is the strongest spam signal in the message.

![Attention heatmap](outputs/attention_heatmap.png)

### 4.7 Answers to the comparison questions

1. **Better test performance:** the **Transformer**, slightly. It had 97.94% accuracy and 0.918 F1, against 97.29% and 0.897 for the LSTM, and it stayed ahead on average over 3 more seeds (F1 0.921 vs 0.910). The margin is about one F1 point.
2. **Trained faster:** **effectively a tie**, at about 25 s for 10 epochs (about 2.5 s per epoch) for both. The Transformer was faster in the main run (24.7 s vs 27.1 s), but slower on average over the extra seeds (26.4 s vs 24.2 s). With messages this short, the LSTM's sequential steps are cheap. The Transformer's parallelism only pays off for long sequences or on GPUs.
3. **Overfitting:** **both overfit, and the LSTM more.** Both reached 100% training accuracy by epoch 8. The LSTM's validation loss was lowest at epoch 3 and then rose and fluctuated (up to 0.20), with validation accuracy swinging between 93.7% and 97.8%. The Transformer's validation loss was lowest at epoch 5 and then rose only slightly, and its validation accuracy stayed around 98%. Early stopping would help both.
4. **Spam detection:** recall was almost identical (91 vs 90 of 98 spam caught; averaged over seeds, 0.898 vs 0.908). But the **Transformer raised far fewer false alarms** (8 vs 14), so it detected spam more *effectively* overall, with higher precision and F1.
5. **Main difference:** **recurrence vs self-attention.** The LSTM reads words one by one and carries information forward in a hidden state. The Transformer looks at all the words at once, with every word attending directly to every other word, and gets word order from positional encodings.
6. **My choice:** the **Transformer** (see the Conclusion).

---

## 5. Conclusion

Both models are very good spam filters for such small networks. Each one classifies about **97-98%** of the unseen test messages correctly and catches about **91-93%** of spam, trained in under 30 seconds on a laptop CPU.

**I prefer the Transformer** for this task:
- **Slightly better results:** higher accuracy (97.94% vs 97.29%) and F1 (0.918 vs 0.897), and still ahead on average over 3 extra seeds.
- **Far fewer false alarms:** 8 vs 14 real messages wrongly flagged, at almost the same spam recall. For a spam filter this is the most important difference, because hiding a genuine message costs a user more than seeing one extra spam.
- **More stable training:** smoother validation curves, and less overfitting than the LSTM.
- **No extra cost:** the same training time and a similar number of parameters.
- **Easier to interpret:** its attention weights show which words drove a decision. Here, they showed "call" and the phone number.

The advantage is **small**, though, and I wouldn't oversell it. The LSTM was more consistent across seeds and caught one more spam message in the main run, and on short texts like SMS the main strength of Transformers, connecting distant words directly and in parallel, has little room to make a difference. The class-weighting experiment also showed that, at about 12.6% spam, special handling for the imbalance gives very little benefit.

**What I learned:**
- Preprocessing decisions matter as much as the model: removing duplicates, splitting before building the vocabulary, and masking the padding.
- With imbalanced data, precision, recall and F1 tell you much more than accuracy.
- With a test set this small, repeating the experiment with different seeds is needed before trusting a small difference between models.
---

## Appendix: Project Tasks and Deliverables Checklist

This appendix maps every task and deliverable in the project description to where it is answered, in this report and in the notebook (`LSTM_vs_Transformer_Spam.ipynb`). It also shows the outputs that the tasks ask for and the main report only summarises: example messages, the model summaries, and the training and validation numbers for every epoch.

### A.1 Project tasks (section 4 of the project description)

| Task | Requirement | In this report | In the notebook |
|---|---|---|---|
| **Task 1** | Load the SMS dataset | §2, A.3 | 1.1 |
| | Display example messages and labels | A.3 | 1.2 |
| | Show ham and spam counts | §2 table and chart, A.3 | 1.3 |
| | Convert labels to numbers (ham = 0, spam = 1) | §2 table | 1.4 |
| | Tokenize and convert to integer sequences | §2 Tokenization, step 1-3 | 1.6 |
| | Pad or truncate to the same length | §2 Tokenization, step 4 | 1.7 |
| | Split into training, validation and test sets | §2 Data split | 1.5 |
| | *Output:* examples, class counts, vocabulary size, maximum sequence length, data shapes | A.3 | 1.2-1.7 |
| **Task 2** | Embedding → LSTM → Dropout → Dense (sigmoid) | §3 LSTM | Task 2 |
| | One LSTM layer with 32 or 64 units | 64 units, §3 | Task 2 |
| | Dropout to reduce overfitting | Dropout(0.5), §3 | Task 2 |
| | One sigmoid output neuron | §3 | Task 2 |
| | Train for 5-10 epochs | 10 epochs, §3 | shared training code |
| | *Output:* model summary | A.4 | Task 2 |
| | *Output:* training and validation accuracy/loss | §4.3, A.5 | Task 2 |
| | *Output:* test results | §4.1, §4.2 | Task 2 |
| **Task 3** | Embedding + positional encoding → multi-head attention → feed-forward → pooling → Dense (sigmoid) | §3 Transformer | Task 3 |
| | One Transformer encoder block | §3 | Task 3 |
| | 2 attention heads | §3 | Task 3 |
| | Embedding dimension 32 or 64 | 64, §3 | Task 3 |
| | One sigmoid output neuron | §3 | Task 3 |
| | Same training and validation data as the LSTM | §2 Data split, §3 | shared training code |
| | *Output:* model summary | A.4 | Task 3 |
| | *Output:* training and validation accuracy/loss | §4.3, A.5 | Task 3 |
| | *Output:* test results | §4.1, §4.2 | Task 3 |
| **Task 4** | Test accuracy, precision, recall, F1 for both models | §4.1 | Task 4 |
| | Confusion matrix for both models | §4.2 | Task 2, Task 3 |
| | Training and validation accuracy plot | §4.3, A.5 | Task 2, 3, 4 |
| | Training and validation loss plot | §4.3, A.5 | Task 2, 3, 4 |
| | Comparison table, with training time | §4.1 | Task 4, section 7 |
| | Answers to the 6 questions | §4.7 | section 7 |

### A.2 Required deliverables (section 5 of the project description)

| Deliverable | Where |
|---|---|
| **A. Notebook:** dataset loading and preparation | notebook Task 1 |
| **A.** LSTM model | notebook Task 2 (`build_lstm`) |
| **A.** Transformer model | notebook Task 3 (`PositionalEncoding`, `TransformerEncoderBlock`, `build_transformer`) |
| **A.** Training code | notebook "Shared training and evaluation code" (`train_model`, `evaluate`) |
| **A.** Evaluation metrics and confusion matrices | notebook Tasks 2-4; `lstm_confusion.png`, `transformer_confusion.png` |
| **A.** Accuracy and loss plots | `lstm_curves.png`, `transformer_curves.png`, `comparison_curves.png` |
| **A.** One easy experiment | notebook section 5: class weighting (report §4.4) |
| **A.** Final comparison | notebook section 7 (report §4.1 and §4.7) |
| **B. Report:** 1. Introduction | §1 |
| **B.** 2. Dataset and preprocessing | §2 |
| **B.** 3. Models | §3 |
| **B.** 4. Results | §4 |
| **B.** 5. Conclusion | §5 |

### A.3 Task 1 outputs

**Example messages** (the first four of each class in the dataset):

| Label | Message |
|---|---|
| ham | Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there… |
| ham | Ok lar... Joking wif u oni... |
| ham | U dun say so early hor... U c already then say... |
| ham | Nah I don't think he goes to usf, he lives around here though |
| spam | Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive… |
| spam | FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for… |
| spam | WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To… |
| spam | Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with cam… |

**Data preparation summary:**

| Item | Value |
|---|---|
| Messages loaded | 5,574 (ham 4,827, spam 747) |
| After removing 403 exact duplicates | 5,171 (ham 4,518, spam 653) |
| Labels | ham = 0, spam = 1 |
| Vocabulary size | 7,745 tokens (including 0 = padding and 1 = `[UNK]`), built from the training set |
| Maximum sequence length | 50 tokens (99.1% of messages fit without truncation; longest message 171 tokens) |
| Training set | X_train (3619, 50), y_train (3619,): 3,162 ham, 457 spam |
| Validation set | X_val (776, 50), y_val (776,): 678 ham, 98 spam |
| Test set | X_test (776, 50), y_test (776,): 678 ham, 98 spam |

### A.4 Model summaries

As printed by Keras' `model.summary()` in the notebook.

**LSTM** (528,769 parameters, all trainable):

| Layer (type) | Output shape | Parameters |
|---|---|---|
| embedding (Embedding, `mask_zero=True`) | (None, 50, 64) | 495,680 |
| lstm (LSTM, 64 units) | (None, 64) | 33,024 |
| dropout (Dropout, 0.5) | (None, 64) | 0 |
| dense (Dense, sigmoid) | (None, 1) | 65 |
| **Total** | | **528,769** |

**Transformer** (520,961 parameters, all trainable):

| Layer (type) | Output shape | Parameters |
|---|---|---|
| input_layer (InputLayer) | (None, 50) | 0 |
| padding_mask (PaddingMask) | (None, 50) | 0 |
| token_embedding (Embedding) | (None, 50, 64) | 495,680 |
| positional_encoding (PositionalEncoding) | (None, 50, 64) | 0 |
| encoder_block (TransformerEncoderBlock: 2-head attention, feed-forward, 2 layer norms) | (None, 50, 64) | 25,216 |
| masked_avg_pool (MaskedAveragePooling) | (None, 64) | 0 |
| dropout (Dropout, 0.3) | (None, 64) | 0 |
| dense (Dense, sigmoid) | (None, 1) | 65 |
| **Total** | | **520,961** |

### A.5 Training and validation accuracy and loss, per epoch

**LSTM** (lowest validation loss at epoch 3, shown in bold in the table):

![LSTM curves](outputs/lstm_curves.png)

| Epoch | Training accuracy | Training loss | Validation accuracy | Validation loss |
|---|---|---|---|---|
| 1 | 92.76% | 0.2819 | 97.16% | 0.0995 |
| 2 | 99.09% | 0.0448 | 96.26% | 0.1210 |
| 3 | 99.56% | 0.0219 | 97.81% | **0.0792** |
| 4 | 99.83% | 0.0116 | 94.46% | 0.1689 |
| 5 | 99.83% | 0.0076 | 94.97% | 0.1525 |
| 6 | 99.92% | 0.0037 | 93.69% | 0.2014 |
| 7 | 99.92% | 0.0045 | 96.65% | 0.1085 |
| 8 | 100.00% | 0.0013 | 97.16% | 0.1092 |
| 9 | 100.00% | 0.0008 | 97.04% | 0.1162 |
| 10 | 100.00% | 0.0005 | 97.29% | 0.1216 |

**Transformer** (lowest validation loss at epoch 5, shown in bold in the table):

![Transformer curves](outputs/transformer_curves.png)

| Epoch | Training accuracy | Training loss | Validation accuracy | Validation loss |
|---|---|---|---|---|
| 1 | 88.70% | 0.2857 | 95.75% | 0.1468 |
| 2 | 97.24% | 0.0833 | 97.29% | 0.0802 |
| 3 | 99.06% | 0.0316 | 98.32% | 0.0671 |
| 4 | 99.39% | 0.0228 | 98.45% | 0.0590 |
| 5 | 99.70% | 0.0122 | 97.94% | **0.0565** |
| 6 | 99.94% | 0.0031 | 97.55% | 0.0752 |
| 7 | 99.92% | 0.0034 | 98.45% | 0.0630 |
| 8 | 100.00% | 0.0005 | 98.45% | 0.0721 |
| 9 | 100.00% | 0.0003 | 98.45% | 0.0767 |
| 10 | 100.00% | 0.0002 | 98.45% | 0.0811 |
