# CS5720 Home Assignment 2 - Q2: Sentiment classification with an LSTM
# Shailesh Dhar Dwivedi (700767923)
#
# Here I train an LSTM to decide whether a movie review from the IMDB dataset is
# positive or negative. Then I evaluate it on the test set with a confusion matrix
# and a classification report (accuracy, precision, recall, F1). I also check how
# precision and recall change when the decision threshold moves.

import os

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, precision_score, recall_score)

os.makedirs("outputs", exist_ok=True)
tf.random.set_seed(42)

VOCAB_SIZE = 10_000  # keep only the 10,000 most common words
MAX_LEN = 200        # every review gets cut or padded to 200 words
EPOCHS = 3

# ---- Step 1: load the IMDB dataset ----
# 50,000 movie reviews, split 25,000 for training and 25,000 for testing.
# Each label is 1 (positive) or 0 (negative), and both classes are balanced.
# Keras gives the reviews already tokenized: each word has been replaced by an
# integer id, where a smaller id means a more common word. num_words=10000 drops
# rare words that would only add noise.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)
print(f"Training reviews: {len(x_train)}, test reviews: {len(x_test)}")

# To show what tokenization looks like, I turn the first review back into words.
# The ids are shifted by 3 because 0, 1 and 2 are reserved for padding,
# start-of-review and unknown word.
word_index = tf.keras.datasets.imdb.get_word_index()
index_word = {i + 3: w for w, i in word_index.items()}
index_word.update({0: "<pad>", 1: "<start>", 2: "<unk>"})
print("\nFirst review as token ids:", x_train[0][:15], "...")
print("Same review decoded:", " ".join(index_word.get(i, "?") for i in x_train[0][:15]), "...")
print("Label:", "positive" if y_train[0] == 1 else "negative")

# ---- Step 2: padding ----
# The reviews all have different lengths, but the model needs every input in a
# batch to be the same size. pad_sequences adds zeros to the front of short
# reviews and cuts long reviews down to MAX_LEN words (keeping the end, which is
# usually where people sum up their opinion).
x_train = tf.keras.utils.pad_sequences(x_train, maxlen=MAX_LEN)
x_test = tf.keras.utils.pad_sequences(x_test, maxlen=MAX_LEN)
print(f"\nAfter padding: train {x_train.shape}, test {x_test.shape}")

# ---- Step 3: build and train the LSTM model ----
# Embedding: turns each word id into a 64-number vector that the model learns.
#   Words that are used in a similar way end up with similar vectors.
# LSTM(64): reads the review word by word and keeps a memory of what it has read.
#   Only its final output (a summary of the whole review) is passed on.
# Dropout: switches off 30% of the values during training to reduce overfitting.
# Dense(1, sigmoid): outputs one number between 0 and 1, the probability that
#   the review is positive.
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(MAX_LEN,)),
    tf.keras.layers.Embedding(VOCAB_SIZE, 64),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

# binary cross-entropy is the standard loss for two-class problems with a sigmoid output
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# validation_split=0.2 keeps 20% of the training reviews aside to check progress
# during training, so the test set stays untouched until the final evaluation
model.fit(x_train, y_train,
          epochs=EPOCHS,
          batch_size=128,
          validation_split=0.2,
          verbose=2)

# ---- Step 4: confusion matrix and classification report ----
# predict gives probabilities, so anything above 0.5 counts as positive
y_prob = model.predict(x_test, batch_size=512, verbose=0).ravel()
y_pred = (y_prob > 0.5).astype(int)

# Confusion matrix layout (rows = actual, columns = predicted):
#   [[true negatives,  false positives],
#    [false negatives, true positives ]]
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:")
print(cm)

# classification_report gives precision, recall and F1 for each class, plus overall accuracy
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["negative", "positive"], digits=4))

# Save the confusion matrix as a picture as well
disp = ConfusionMatrixDisplay(cm, display_labels=["negative", "positive"])
disp.plot(cmap="Blues", values_format="d")
plt.title("IMDB sentiment - confusion matrix")
plt.tight_layout()
plt.savefig(os.path.join("outputs", "q2_confusion_matrix.png"), dpi=120)
print("Saved confusion matrix to outputs/q2_confusion_matrix.png")

# ---- Step 5: precision-recall tradeoff ----
# 0.5 isn't the only possible cutoff. Raising the threshold means the model only
# says "positive" when it's very sure, so precision goes up but it misses more
# positive reviews (recall goes down). Lowering it does the opposite.
print("\nEffect of the decision threshold on the positive class:")
print(f"{'threshold':>10}{'precision':>11}{'recall':>9}")
for t in [0.3, 0.5, 0.7, 0.9]:
    pred_t = (y_prob > t).astype(int)
    p = precision_score(y_test, pred_t)
    r = recall_score(y_test, pred_t)
    print(f"{t:>10}{p:>11.4f}{r:>9.4f}")

# ---- Extra: try the model on reviews I wrote myself ----
# The new text has to be encoded the same way as the training data: words to ids
# (+3 offset), unknown or rare words become 2, and then the result is padded.
def encode_review(text):
    ids = [1]  # start token
    for word in text.lower().split():
        i = word_index.get(word.strip(".,!?"), -1) + 3
        ids.append(i if 3 <= i < VOCAB_SIZE else 2)
    return tf.keras.utils.pad_sequences([ids], maxlen=MAX_LEN)

print("\nMy own test reviews:")
for review in ["This movie was absolutely wonderful, the acting was brilliant and I loved it",
               "Terrible film. Boring story, bad acting and a complete waste of time"]:
    prob = model.predict(encode_review(review), verbose=0)[0, 0]
    label = "positive" if prob > 0.5 else "negative"
    print(f"  {label:<8} ({prob:.3f})  {review}")
