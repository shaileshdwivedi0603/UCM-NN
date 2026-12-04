# CNN and RNN Project Report

**CS5720 Neural Networks and Deep Learning, University of Central Missouri, Fall 2026**

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

All code, outputs and figures come from `CNN_RNN_Project.ipynb`. All the numbers in this report are taken from `outputs/results.json`, which the notebook writes at the end of its run.

---

## 1. Introduction

**Convolutional Neural Networks (CNNs)** are designed for data with a grid structure, like images. Instead of connecting every pixel to every neuron, a convolution layer slides small learned filters over the image. Each filter detects one local pattern, such as an edge or a texture, wherever it appears (weight sharing), and produces a **feature map** showing where that pattern was found. **Pooling** layers shrink the feature maps, which keeps the model small and tolerant to small shifts. Stacking these layers lets the network build up from simple edges to complete object shapes.

**Recurrent Neural Networks (RNNs)** are designed for **sequences**, where order matters, like text or time series. An RNN reads one element at a time and keeps a **hidden state**, a memory vector that is updated at each step from the new input and the previous state. This recurrent connection lets the model use earlier context when it processes later elements. **LSTM** and **GRU** units add gates that control what is remembered and forgotten, so information can be carried across much longer sequences.

**Goals of the project:**
1. **Task A:** build, train and evaluate a CNN for multi-class image classification (Fashion-MNIST), diagnose its behaviour, and improve it with a controlled experiment.
2. **Task B:** build, train and evaluate recurrent models for text sentiment classification (IMDB), and compare SimpleRNN, LSTM and GRU in a controlled experiment.
3. Explain, using the results as evidence, why each architecture suits its data.

---

## 2. Dataset and Preprocessing

### Task A: Fashion-MNIST

| Property | Value |
|---|---|
| Input | 28 × 28 grayscale images of clothing, pixel values 0-255 |
| Target | 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot |
| Training set | 60,000 images (54,000 for training, 6,000 kept for validation) |
| Test set | 10,000 images |
| Class distribution | perfectly balanced: 6,000 training and 1,000 test images per class |

![Class distribution](outputs/cnn_class_distribution.png)
![Sample images](outputs/cnn_sample_images.png)

**Preprocessing:**
- pixels were divided by 255 to scale them to [0, 1]
- a channel dimension was added, so each image goes from (28, 28) to (28, 28, 1), the shape Conv2D expects
- labels were kept as integers 0-9, with sparse categorical cross-entropy as the loss
- the last 10% of the training set was used for validation

The classes are balanced, so accuracy is a fair headline metric and no resampling was needed.

### Task B: IMDB movie reviews

| Property | Value |
|---|---|
| Input | movie reviews as sequences of word ids (vocabulary limited to the 10,000 most frequent words) |
| Target | sentiment: 0 = negative, 1 = positive (2 classes) |
| Training set | 25,000 reviews (20,000 for training, 5,000 kept for validation) |
| Test set | 25,000 reviews |
| Label distribution | perfectly balanced: 12,500 negative and 12,500 positive in each split |
| Review length | mean 239 words, median 178, minimum 11, maximum 2,494, 90th percentile 467 |

![Sequence lengths and labels](outputs/rnn_data_distribution.png)

**How words become numbers:** Keras provides IMDB already tokenized. Every word was given an integer id by how frequent it is, ids 0, 1 and 2 are reserved for padding, start-of-review and unknown words, and any word outside the top 10,000 becomes the "unknown" id. In the model, an **Embedding layer** maps each id to a learned 64-dimensional vector, so words used in similar ways end up with similar vectors.

**Preprocessing:** the reviews have very different lengths (the distribution is right-skewed with a long tail), so every review was **padded or truncated to 200 words** with `pad_sequences`. Zeros were added at the start of short reviews, and long reviews were cut from the start so that the last 200 words were kept, where reviewers usually give their verdict. 57.3% of reviews fit in 200 words completely. This length keeps CPU training time reasonable while still being long enough to test how well each model handles long-range dependencies.

---

## 3. CNN Method

**Baseline architecture** (421,642 parameters):

```
Input 28×28×1
→ Conv2D(32, 3×3, ReLU, same) → MaxPool(2×2)        28×28×32 → 14×14×32
→ Conv2D(64, 3×3, ReLU, same) → MaxPool(2×2)        14×14×64 → 7×7×64
→ Flatten (3,136) → Dense(128, ReLU) → Dense(10, softmax)
```

**Modified architecture (experiment):** identical, plus **Dropout(0.25)** after each pooling layer and **Dropout(0.5)** after Dense(128). Dropout has no weights, so the parameter count stays at 421,642.

**Why this suits image data:**
- **Local patterns:** in an image, the important information is in neighbouring pixels, like an edge, a collar or a shoe sole. Small 3×3 filters look at exactly these local neighbourhoods.
- **Weight sharing:** the same filter is applied everywhere, so a pattern is recognised wherever it appears. This also needs far fewer weights than a fully connected network on raw pixels.
- **A hierarchy of features:** the first block learns simple edges, and the second combines them into garment parts. The feature-map figure below shows this for the first layer. Different filters respond to the sole (horizontal edges), the heel (vertical edges), the top edge of the shoe, or the whole bright area.
- **Pooling** halves the spatial size twice (28→14→7). It reduces the number of weights in the Dense layer by 16×, adds tolerance to small shifts, and widens the area each later filter can see.

![Feature maps](outputs/cnn_feature_maps.png)

---

## 4. RNN Method

**Architecture** (the same for all three variants, apart from the recurrent layer):

```
Input: 200 word ids
→ Embedding(10,000 → 64)
→ SimpleRNN(64)  /  LSTM(64)  /  GRU(64)      (only the final hidden state is returned)
→ Dense(1, sigmoid)                           probability that the review is positive
```

| Variant | Parameters | How the hidden state is updated |
|---|---|---|
| SimpleRNN | 648,321 | h_t = tanh(W·x_t + U·h_{t−1} + b): completely rewritten at every step |
| LSTM | 673,089 | a separate cell state, controlled by forget, input and output gates; updated mainly by addition |
| GRU | 665,025 | update and reset gates mix the old state with a new candidate; no separate cell state |

(Most of the parameters, 640,000, are in the embedding layer.)

**Sequence representation:** each review is a sequence of 200 time steps. At each step, the model receives one word's embedding vector and updates its hidden state. After the 200th step, the final hidden state, a 64-number summary of the whole review, goes to the sigmoid output.

**Why this suits sequential data:** sentiment depends on word order and context. "not good" is the opposite of "good", and "but" often flips the meaning of what came before. An RNN processes the words in order and carries information forward in its hidden state, so it can model these dependencies. It also handles variable-length sequences naturally, and the same weights are used at every time step.

---

## 5. Experimental Setup

### Training settings

| Setting | Task A: CNN | Task B: RNN |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Batch size | 128 | 128 |
| Epochs | 15 | 5 |
| Loss | sparse categorical cross-entropy | binary cross-entropy |
| Validation | 10% of training data | 20% of training data |
| Other | — | 64 recurrent units, 64-d embedding, max length 200 |
| Random seed | 42, reset before every model | 42, reset before every model |
| Hardware | laptop CPU (TensorFlow 2.21, Windows) | same |

### Controlled experiments

- **CNN experiment: adding dropout.** The baseline and the modified CNN differ **only** in the three Dropout layers. The layers, filters, optimizer, learning rate, batch size, epochs, data split and seed are all identical. *Hypothesis:* the baseline will overfit, and dropout will reduce the train/validation gap and improve test accuracy.
- **RNN experiment: SimpleRNN vs LSTM vs GRU.** The three models differ **only** in the type of recurrent layer, with the same number of units (64), embedding, sequence length, optimizer, learning rate, batch size, epochs and seed. *Hypothesis:* the gated LSTM and GRU will learn the long 200-step dependencies better than the SimpleRNN, which suffers from vanishing gradients.

All models were evaluated once, on the unseen test set, after training. The test set was never used for training or model selection.

---

## 6. Results

### 6.1 CNN (Task A)

**Learning curves, baseline and dropout model on the same axes** (solid = training, dashed = validation):

![CNN curves comparison](outputs/cnn_curves_comparison.png)

The individual curves are in `outputs/cnn_curves_baseline.png` and `outputs/cnn_curves_dropout.png`.

**Experiment comparison (original vs modified):**

| Model | Params | Train time | Final train acc | Final val acc | Train−val gap | Best val-loss epoch | **Test acc** | Test loss | Macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 421,642 | 433 s | 97.39% | 91.25% | +6.14 pts | 9 of 15 | 90.81% | 0.331 | 0.906 |
| CNN + Dropout | 421,642 | 295 s | 91.73% | 92.35% | −0.62 pts | 15 of 15 | **91.91%** | **0.223** | **0.918** |

Validation loss per epoch:
- **Baseline:** 0.347, 0.294, 0.261, 0.249, 0.243, 0.237, 0.232, 0.232, **0.228**, 0.232, 0.252, 0.304, 0.312, 0.302, 0.291
- **Dropout:** 0.384, 0.328, 0.304, 0.280, 0.258, 0.255, 0.239, 0.234, 0.228, 0.221, 0.221, 0.215, 0.213, 0.211, **0.208**

**Per-class F1 on the test set:**

| Class | Baseline | Dropout | | Class | Baseline | Dropout |
|---|---|---|---|---|---|---|
| T-shirt/top | 0.852 | 0.869 | | Sandal | 0.977 | 0.988 |
| Trouser | 0.990 | 0.989 | | **Shirt** | **0.715** | **0.749** |
| Pullover | 0.865 | 0.882 | | Sneaker | 0.946 | 0.968 |
| Dress | 0.917 | 0.914 | | Bag | 0.982 | 0.986 |
| Coat | 0.857 | 0.868 | | Ankle boot | 0.959 | 0.972 |

**Confusion matrix (best CNN, with dropout):**

![CNN confusion matrix](outputs/cnn_confusion_dropout.png)

The baseline's matrix is in `outputs/cnn_confusion_baseline.png`. The most frequent confusions (true → predicted) were:

| Baseline | Count | CNN + Dropout | Count |
|---|---|---|---|
| Shirt → T-shirt/top | 150 | Shirt → T-shirt/top | 137 |
| Shirt → Coat | 118 | T-shirt/top → Shirt | 64 |
| Shirt → Pullover | 81 | Coat → Pullover | 62 |
| Pullover → Coat | 62 | Shirt → Pullover | 61 |
| T-shirt/top → Shirt | 56 | Shirt → Coat | 57 |

### 6.2 RNN (Task B)

**Learning curves, all three variants on the same axes** (solid = training, dashed = validation):

![RNN curves comparison](outputs/rnn_curves_comparison.png)

The individual curves are in `outputs/rnn_curves_simplernn.png`, `outputs/rnn_curves_lstm.png` and `outputs/rnn_curves_gru.png`.

**Experiment comparison (test set, threshold 0.5, positive class = 1):**

| Model | Params | Train time | Final train acc | Final val acc | Best val-loss epoch | **Test acc** | Precision | Recall | **F1** |
|---|---|---|---|---|---|---|---|---|---|
| SimpleRNN | 648,321 | 40 s | 96.30% | 77.36% | 3 of 5 | 76.76% | 0.752 | 0.799 | 0.775 |
| **LSTM** | 673,089 | 139 s | 94.37% | 87.54% | 1 of 5 | **86.30%** | 0.878 | 0.843 | **0.860** |
| GRU | 665,025 | 137 s | 93.80% | 83.00% | 2 of 5 | 81.48% | 0.937 | 0.675 | 0.785 |

Validation accuracy per epoch:
- **SimpleRNN:** 74.2%, 79.0%, 81.4%, **65.8%**, 77.4%
- **LSTM:** 87.0%, 86.9%, 85.8%, 84.3%, 87.5%
- **GRU:** 83.6%, 86.5%, 83.0%, **87.4%**, 83.0%

![RNN metrics](outputs/rnn_metrics_comparison.png)

**Confusion matrices (rows = actual, columns = predicted):**

| Model | True neg. | False pos. | False neg. | True pos. |
|---|---|---|---|---|
| SimpleRNN | 9,205 | 3,295 | 2,514 | 9,986 |
| **LSTM** | 11,037 | 1,463 | 1,961 | 10,539 |
| GRU | 11,937 | 563 | 4,066 | 8,434 |

![LSTM confusion matrix](outputs/rnn_confusion_best.png)

### 6.3 Best result from each part of the project

| Component | Dataset | Best model | Test accuracy | F1 |
|---|---|---|---|---|
| Task A: CNN image classification | Fashion-MNIST (10 classes) | CNN + Dropout | **91.91%** | 0.918 (macro) |
| Task B: RNN sequence classification | IMDB (2 classes) | LSTM | **86.30%** | 0.860 |

---

## 7. Discussion

### CNN

**What worked:** even the small baseline CNN passed 90% test accuracy. Classes with a distinctive shape were almost always right: F1 was 0.99 for Trouser and Bag and 0.97-0.99 for the footwear classes. The feature maps confirm that the first-layer filters learned useful, interpretable detectors (sole edges, heel edges, top contours, filled regions), which the second block combines into class-specific shapes.

**Overfitting in the baseline:** the learning curves show clear overfitting. Training loss fell steadily to 0.075 (97.4% training accuracy), but **validation loss bottomed out at epoch 9 (0.228) and then rose to about 0.30**. By the end there was a 6.1-point gap between training and validation accuracy. After about epoch 9, the network was memorising details of individual training images. It wasn't underfitting, since its training accuracy was very high.

**Effect of dropout:** the experiment confirmed the hypothesis. With dropout, **validation loss fell at every single epoch** (best at epoch 15, 0.208), the train/validation gap disappeared (−0.6 points), and test accuracy went from **90.81% to 91.91%**, with a 33% lower test loss (0.331 → 0.223). F1 went up for 8 of the 10 classes, including the hardest ones (Shirt +0.034, Pullover +0.017). Dropout randomly switches off 25-50% of the activations at every training step. That stops the network from relying on any single feature or co-adapted group of neurons, and forces it to learn redundant, more general features. It acts like training an ensemble of smaller networks. The cost is slower fitting of the training set: 91.7% training accuracy vs 97.4% for the baseline. The dropout model was still improving at epoch 15, so more epochs would probably help it further, while the baseline should have been stopped at about epoch 9. (Its recorded training time was shorter, 295 s vs 433 s, but that's normal timing noise on a laptop CPU. Dropout itself adds a tiny amount of work per step, so in practice both models cost about the same per epoch.)

**Remaining errors:** almost all the mistakes are between **upper-body garments**, and **Shirt** is by far the hardest class: only 709 of 1,000 shirts were correct with the dropout model, with 137 predicted as T-shirt/top and 61 as Pullover. At 28×28 grayscale, a shirt, T-shirt, pullover and coat have almost the same torso-shaped silhouette. The features that tell them apart, like buttons, collars, cuffs, fabric texture and sleeve length, are only a few pixels wide or lost completely at this resolution. Some of these errors are probably due to the data itself (even people disagree on some of these labels), so a modest CNN shouldn't be expected to separate them perfectly. Possible improvements are a deeper network or batch normalization to capture finer texture, and data augmentation.

### RNN

**SimpleRNN, the initial model:** the SimpleRNN fit the training data well (96.3%) but generalised poorly and unstably. Its **validation accuracy fell from 81.4% to 65.8% between epochs 3 and 4** and then recovered to 77.4%, and its validation loss rose sharply after epoch 3. Its test accuracy was the lowest at **76.8%**, with errors in both directions (3,295 false positives and 2,514 false negatives). This is what you'd expect from a basic RNN on 200-step sequences. Its hidden state is completely rewritten at every step, and its gradient is multiplied by the recurrent weights 200 times during backpropagation, so it either **vanishes**, meaning the words far from the end barely affect learning, or **explodes**, making the training unstable. The model ends up relying mostly on the last few words of each review, which may say nothing about the sentiment.

**LSTM, the best model:** replacing the SimpleRNN with an LSTM (the only change) increased test accuracy by **9.5 points to 86.3%** and F1 from 0.775 to **0.860**, with balanced precision (0.878) and recall (0.843). Its validation accuracy stayed within a narrow 84-88% band at every epoch, compared with the SimpleRNN's 66-81% swings. The LSTM's cell state is updated mainly by addition, controlled by its forget gate, so information and gradients can flow across many time steps. It can remember a strong sentiment word from early in a review until the end.

**GRU, the most interesting result:** the GRU's **validation accuracy reached 87.4% at epoch 4, the highest of all three models**, which shows that gating helps the GRU just as much as the LSTM. But its validation loss jumped at epoch 5 (0.345 → 0.475), and the final model became biased towards predicting "negative". That gave very high precision (0.937), but it **missed 4,066 positive reviews** (recall 0.675), so its test accuracy was only 81.5%. Its F1 (0.785) was only slightly better than the SimpleRNN's. The GRU wasn't fundamentally weaker. The fixed 5-epoch schedule simply ended on a bad epoch. With **early stopping** (restoring the weights from the epoch with the best validation loss), its result would likely be close to the LSTM's.

**Overfitting in all variants:** all three recurrent models overfit quickly. Training accuracy kept rising to 94-96%, while validation loss was lowest at epochs 1-3 and then increased. The LSTM's validation loss was actually lowest after the first epoch (0.304), and its validation accuracy stayed high only because its predictions remained well-calibrated. With 640,000 embedding weights and only 20,000 training reviews, the models have a lot of capacity to memorise. Natural next steps are early stopping, dropout or recurrent dropout, and a smaller embedding or a pretrained one.

**Training efficiency:** the SimpleRNN was about 3.5× faster (40 s vs about 138 s), because LSTM and GRU cells have four and three times as many weight matrices to compute at each step. The GRU was very slightly faster than the LSTM and has 8,000 fewer parameters.

### Comparing the two architectures

Both tasks show the same two lessons. First, **the architecture has to match how the data is structured**: convolution and pooling for local spatial patterns in images, and gated recurrence for long-range dependencies in ordered text. Second, **validation curves are essential**. In both tasks they revealed overfitting that the training metrics alone would have hidden, and they showed exactly where training should have stopped.

---

## 8. Conclusion

- **Task A:** a two-block CNN reached **90.81%** test accuracy on Fashion-MNIST, but its learning curves showed overfitting after epoch 9. Adding **dropout**, the only change in a controlled experiment, removed the train/validation gap, kept validation loss falling for all 15 epochs, and improved test accuracy to **91.91%** (macro F1 0.918) with no extra parameters. The remaining errors are mostly between visually similar upper-body garments, with Shirt being the hardest class.
- **Task B:** on IMDB, a **SimpleRNN** reached only **76.8%** and trained unstably, as expected from vanishing and exploding gradients over 200-word sequences. Swapping in an **LSTM**, the only change, gave the best and most stable model (**86.3%** accuracy, F1 0.860). The **GRU** reached the highest validation accuracy of all (87.4% at epoch 4), but ended on a worse epoch (81.5% test accuracy), which shows how much a fixed epoch count can hurt and why early stopping matters.

**What I learned:** CNNs work well on images because local filters, weight sharing and pooling match the spatial structure of the data, and the learned filters can be visualised and understood. RNNs suit sequences because their hidden state carries context forward, but a basic RNN can't hold information over long sequences. The gates in an LSTM or GRU are what make long-range dependencies learnable in practice. Most importantly, a good result has to be backed up by evidence: learning curves, class-level metrics, confusion matrices and controlled one-variable experiments are what show *why* a model works or fails, not just its accuracy.

---

## Appendix: Required Results and Evidence

Every item that section 5 of the project description requires, and where to find it. The figures are also in the `outputs/` folder of the code package, and the notebook shows them all with their outputs.

| Required evidence | In this report | Figure / file |
|---|---|---|
| CNN training and validation accuracy curve | §6.1 (both models, left panel), A.1 | `cnn_curves_baseline.png`, `cnn_curves_dropout.png`, `cnn_curves_comparison.png` |
| CNN training and validation loss curve | §6.1 (both models, right panel), A.1 | same files (right panel) |
| CNN confusion matrix | §6.1 (with dropout), A.2 (baseline) | `cnn_confusion_dropout.png`, `cnn_confusion_baseline.png` |
| CNN original-versus-modified experiment comparison | §6.1 comparison table, per-class F1 table, top confusions; §7 | `cnn_curves_comparison.png`, `results.json` |
| RNN training and validation accuracy curve | §6.2 (all three variants, left panel), A.1 | `rnn_curves_simplernn.png`, `rnn_curves_lstm.png`, `rnn_curves_gru.png`, `rnn_curves_comparison.png` |
| RNN training and validation loss curve | §6.2 (all three variants, right panel), A.1 | same files (right panel) |
| RNN confusion matrix or class-level evaluation | §6.2 confusion-matrix table (all three) and LSTM matrix, A.2 (SimpleRNN); classification reports in the notebook | `rnn_confusion_best.png`, `rnn_confusion_simplernn.png` |
| RNN architecture or hyperparameter experiment comparison | §6.2 comparison table and metrics chart; §7 | `rnn_metrics_comparison.png`, `results.json` |
| Concise table of the best result from each component | §6.3 | `results.json` (`summary`) |

### A.1 Individual learning curves

Solid lines are training and dashed lines are validation, with accuracy on the left and loss on the right.

**Task A: baseline CNN**

![Baseline CNN curves](outputs/cnn_curves_baseline.png)

**Task A: CNN + Dropout**

![CNN + Dropout curves](outputs/cnn_curves_dropout.png)

**Task B: SimpleRNN (initial model)**

![SimpleRNN curves](outputs/rnn_curves_simplernn.png)

**Task B: LSTM**

![LSTM curves](outputs/rnn_curves_lstm.png)

**Task B: GRU**

![GRU curves](outputs/rnn_curves_gru.png)

### A.2 Additional confusion matrices

**Task A: baseline CNN** (compare with the dropout model in §6.1)

![Baseline CNN confusion matrix](outputs/cnn_confusion_baseline.png)

**Task B: SimpleRNN** (compare with the LSTM in §6.2)

![SimpleRNN confusion matrix](outputs/rnn_confusion_simplernn.png)
