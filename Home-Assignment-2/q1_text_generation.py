# CS5720 Home Assignment 2 - Q1: LSTM text generation
# Shailesh Dhar Dwivedi (700767923)
#
# Here I train a character-level LSTM on Shakespeare's text. The model reads a
# sequence of characters and learns to predict the next one. Once it's trained,
# I generate new text by feeding the model a starting phrase and sampling one
# character at a time. I do this at a few different temperatures to show how
# temperature controls how random the output is.

import os

import numpy as np
import tensorflow as tf

os.makedirs("outputs", exist_ok=True)

# seeds so the training and the sampled text come out the same each run
tf.random.set_seed(42)
np.random.seed(42)

NUM_CHARS = 400_000  # how much of the text to train on (full file is ~1.1M chars)
SEQ_LEN = 100        # how many characters the model sees at once
BATCH_SIZE = 64
EPOCHS = 20

# ---- Step 1: load the text dataset ----
# This is the Shakespeare text file TensorFlow uses in its own tutorials.
# get_file downloads it once and caches it, so later runs don't download again.
path = tf.keras.utils.get_file(
    "shakespeare.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt")
with open(path, "rb") as f:
    text = f.read().decode("utf-8")

# I only use the first part of the text so training finishes in a few minutes
# on a laptop CPU. More text would give better results but take a lot longer.
text = text[:NUM_CHARS]
print(f"Training on {len(text):,} characters")
print("Sample of the text:\n" + text[:250] + "\n")

# ---- Step 2: turn the text into a sequence of numbers ----
# The model can't work with letters directly, so each unique character
# (letters, punctuation, spaces, newlines) gets its own integer id.
vocab = sorted(set(text))
char2idx = {ch: i for i, ch in enumerate(vocab)}  # 'a' -> 39, etc.
idx2char = np.array(vocab)                        # 39 -> 'a', used when generating
print(f"Unique characters (vocabulary size): {len(vocab)}")

encoded = np.array([char2idx[ch] for ch in text])

# Cut the long sequence into chunks of SEQ_LEN + 1 characters. For each chunk,
# the input is the first 100 characters and the target is the same chunk shifted
# one place to the right. So at every position the model learns to predict the
# character that comes next.
#   chunk  = "Hello"
#   input  = "Hell"
#   target = "ello"
def split_input_target(chunk):
    return chunk[:-1], chunk[1:]

dataset = (tf.data.Dataset.from_tensor_slices(encoded)
           .batch(SEQ_LEN + 1, drop_remainder=True)  # make the chunks
           .map(split_input_target)                  # input/target pairs
           .shuffle(10_000)                          # mix up the order
           .batch(BATCH_SIZE, drop_remainder=True)   # group into batches
           .prefetch(tf.data.AUTOTUNE))              # prepare next batch while training

# ---- Step 3: define the LSTM model ----
# Embedding: instead of one-hot vectors, each character id is mapped to a
#   learned vector of 64 numbers. It does the same job as one-hot encoding but
#   it's smaller and the model can learn which characters are similar.
# LSTM: the recurrent layer. It reads the characters one by one and keeps a
#   memory (cell state) of what it has seen so far. return_sequences=True makes
#   it output a prediction at every position, not just the last one.
# Dense: one output per character in the vocabulary. These are raw scores
#   (logits); the softmax is applied later, when I sample.
vocab_size = len(vocab)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(None,)),  # None = sequences of any length
    tf.keras.layers.Embedding(vocab_size, 64),
    tf.keras.layers.LSTM(256, return_sequences=True),
    tf.keras.layers.Dense(vocab_size),
])

# from_logits=True because the Dense layer outputs raw scores, not probabilities.
# The targets are integer ids, so the "sparse" version of the loss is used.
model.compile(optimizer="adam",
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.summary()

# ---- Step 4a: train the model ----
history = model.fit(dataset, epochs=EPOCHS, verbose=2)


# ---- Step 4b: generate text one character at a time ----
def generate_text(seed, length=300, temperature=1.0):
    # Start from the seed text and keep adding one predicted character at a time.
    ids = [char2idx[ch] for ch in seed]
    generated = []
    for _ in range(length):
        # Feed the last SEQ_LEN characters and take the model's prediction for
        # the very last position, i.e. its guess for the next character.
        x = np.array([ids[-SEQ_LEN:]])
        logits = model(x, training=False)[0, -1].numpy().astype("float64")

        # Temperature scaling: divide the scores by the temperature before softmax.
        #   temperature < 1 makes the scores more spread out, so the most likely
        #     character wins almost every time (safe but repetitive text)
        #   temperature > 1 makes the scores closer together, so unlikely
        #     characters get picked more often (creative but messy text)
        logits = logits / temperature

        # softmax turns the scores into probabilities that add up to 1
        # (subtracting the max first avoids overflow with large numbers)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()

        # Sample the next character from those probabilities instead of always
        # picking the top one. Always picking the top one tends to get stuck in loops.
        next_id = np.random.choice(vocab_size, p=probs)
        ids.append(next_id)
        generated.append(idx2char[next_id])
    return seed + "".join(generated)


seed = "ROMEO: "
samples = []
for temp in [0.2, 0.5, 1.0, 1.5]:
    sample = generate_text(seed, length=300, temperature=temp)
    block = f"===== temperature = {temp} =====\n{sample}\n"
    print("\n" + block)
    samples.append(block)

# save the samples to a file so I can include them in the README
with open(os.path.join("outputs", "q1_generated_text.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(samples))
print("Saved generated text to outputs/q1_generated_text.txt")

# ---- Step 5: temperature (explained in more detail in the README) ----
print("""
Temperature controls how random the sampling is:
  low  (0.2) -> very predictable, picks the most likely characters, often repeats itself
  1.0        -> samples from the model's actual probabilities
  high (1.5) -> much more random, more spelling mistakes and odd words""")
