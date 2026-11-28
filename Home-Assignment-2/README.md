# CS5720 Neural Networks and Deep Learning - Home Assignment 2

University of Central Missouri, Fall 2026

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

## Files

- `q1_text_generation.py` - Q1, character-level LSTM trained on Shakespeare, text generation at different temperatures
- `q2_sentiment_imdb.py` - Q2, LSTM sentiment classifier on IMDB with confusion matrix and classification report
- `q3_convolution.py` - Q3, convolution with stride 1/2 and VALID/SAME padding
- `q4_task1_sobel_edges.py` - Q4 Task 1, Sobel X and Sobel Y edge detection with OpenCV
- `q4_task2_pooling.py` - Q4 Task 2, 2x2 max pooling and average pooling
- `q5_task1_alexnet.py` - Q5 Task 1, simplified AlexNet
- `q5_task2_resnet.py` - Q5 Task 2, residual block and a small ResNet
- `outputs/` - generated text, confusion matrix and edge detection images
- `images/sample.png` - sample image used for edge detection

## How to run

I used Python 3.12 and TensorFlow 2.21 on Windows.

```
cd Home-Assignment-2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python q1_text_generation.py
python q2_sentiment_imdb.py
python q3_convolution.py
python q4_task1_sobel_edges.py
python q4_task2_pooling.py
python q5_task1_alexnet.py
python q5_task2_resnet.py
```

Q1 and Q2 train models, so they take a few minutes each on a CPU (Q1 took about 30 seconds per epoch on my laptop). The others finish in a few seconds. The Shakespeare text and the IMDB dataset are downloaded automatically the first time.

---

## Q1. RNN for Text Generation

**Dataset:** I used the Shakespeare text that TensorFlow provides for its tutorials. To keep training time reasonable on a CPU, I only used the first 400,000 characters.

**Preparing the text:** Every unique character (letters, punctuation, spaces, newlines) gets an integer id. There are 63 unique characters. The text is cut into chunks of 101 characters. In each chunk the input is the first 100 characters and the target is the same text shifted one place to the right, so at every position the model learns to predict the next character.

**Model:**
- Embedding(63, 64): turns each character id into a learned vector. I used this instead of one-hot encoding because it's smaller and can learn which characters are similar.
- LSTM(256, return_sequences=True): reads the characters in order and keeps a memory of what came before.
- Dense(63): a score for each possible next character.

I trained it with Adam for 20 epochs. The loss dropped from 3.29 after the first epoch to 1.57 after the last.

**Generating text:** I start with the seed "ROMEO: ". At each step the model predicts scores for the next character, the scores are divided by the temperature and passed through softmax to get probabilities, and then one character is sampled from those probabilities. The new character is added to the input and the process repeats, 300 times. The full output is in `outputs/q1_generated_text.txt`. Here are short parts of it:

**Temperature 0.2**
```
ROMEO: I would the word the man the comest the gods
The prove the sent the forth the sentle in the sentle
The surner the stranger have and hearth the peart
```

**Temperature 0.5**
```
ROMEO: And to him a word for this not the bost
That that ston the people with a mant

KING RICHARD III:
Well a consul the was your lord.
```

**Temperature 1.0**
```
ROMEO: END MENCER:
Nay:
Gold in motells! Heil if fiest that that so. That be dued's hous;
Our excill and bloke,
```

**Temperature 1.5**
```
ROMEO: HAPk:
Veelime, herg's us,
Dild tumbh weee; thanking--wher ar; Richmendesl.

LANS SCATLONFOUN:
```

The model clearly picked up the structure of a play: character names in capitals followed by a colon, line breaks, and short lines of verse. For a small model trained for only a few minutes, most of the words are real English words.

### Temperature scaling

The model outputs a score (logit) for every possible next character. Before the softmax, those scores are divided by the temperature T:

```
probabilities = softmax(logits / T)
```

- **Low temperature (T < 1)** makes the differences between the scores bigger, so the most likely character gets almost all the probability. The output is safe and mostly made of real words, but very repetitive. At 0.2 the model keeps repeating "the" and "sentle".
- **T = 1** samples from the model's actual probabilities, without changing them.
- **High temperature (T > 1)** makes the scores closer together, so unlikely characters get picked much more often. The text gets more varied and surprising, but also full of made-up words and random capital letters, like "Veelime" and "CitstinNK" at 1.5.

So temperature controls the tradeoff between predictable and creative text. In my results, 0.5 gave the best balance: it's mostly real words but doesn't loop.

---

## Q2. Sentiment Classification Using an LSTM

**Dataset:** IMDB from `tensorflow.keras.datasets.imdb`, with 25,000 reviews for training and 25,000 for testing. Half are positive and half negative.

**Preprocessing:**
- **Tokenization:** Keras provides the reviews already tokenized, with each word replaced by an integer id. I kept only the 10,000 most common words. As a check, the script decodes the first review back into words: "this film was just brilliant casting location scenery story...".
- **Padding:** Every review is cut or zero-padded to 200 words with `pad_sequences`, so they can be processed in batches.

**Model:** Embedding(10000, 64), then LSTM(64), then Dropout(0.3), then Dense(1, sigmoid). It was trained for 3 epochs with Adam and binary cross-entropy, with 20% of the training data used for validation.

**Confusion matrix (test set, threshold 0.5):**

|  | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 11206 | 1294 |
| **Actual positive** | 2148 | 10352 |

![Confusion matrix](outputs/q2_confusion_matrix.png)

**Classification report:**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Negative | 0.8391 | 0.8965 | 0.8669 |
| Positive | 0.8889 | 0.8282 | 0.8575 |
| **Accuracy** | | | **0.8623** |

I also tried the model on two reviews I wrote. "This movie was absolutely wonderful, the acting was brilliant and I loved it" got 0.982 (positive), and "Terrible film. Boring story, bad acting and a complete waste of time" got 0.004 (negative).

### Why the precision-recall tradeoff matters

- **Precision** (for the positive class): out of all the reviews the model called positive, how many really were positive.
- **Recall**: out of all the reviews that really were positive, how many the model found.

You usually can't maximise both at once. The model outputs a probability, and the threshold decides where "positive" starts. I printed what happens when the threshold changes:

| Threshold | Precision | Recall |
|---|---|---|
| 0.3 | 0.8637 | 0.8691 |
| 0.5 | 0.8889 | 0.8282 |
| 0.7 | 0.9117 | 0.7754 |
| 0.9 | 0.9438 | 0.6238 |

A higher threshold makes the model more careful. When it says "positive" it's right more often, but it misses many more positive reviews.

Which way to lean depends on what the classifier is used for and which mistake costs more. For example:
- A company that monitors reviews to catch **unhappy customers** cares most about **recall on negative reviews**. Missing a complaint is worse than looking at a few extra reviews that turn out to be fine.
- A site that automatically shows **positive reviews as testimonials** needs **high precision**. Showing a negative review as praise would be embarrassing, even if some good reviews get left out.

Accuracy alone hides all of this. My model has 86% accuracy, but it's better at catching negative reviews (recall 0.90) than positive ones (recall 0.83). The F1-score combines precision and recall into one number when both matter equally.

---

## Q3. Convolution with Different Stride and Padding

The 5x5 input (numbers 1 to 25) is convolved with the 3x3 Laplacian kernel `[[0,1,0],[1,-4,1],[0,1,0]]` using `tf.nn.conv2d`. I also wrote a small NumPy convolution to double check the VALID results. Both versions match.

**Stride 1, VALID → 3x3**
```
[[0 0 0]
 [0 0 0]
 [0 0 0]]
```

**Stride 1, SAME → 5x5**
```
[[  4   3   2   1  -6]
 [ -5   0   0   0 -11]
 [-10   0   0   0 -16]
 [-15   0   0   0 -21]
 [-46 -27 -28 -29 -56]]
```

**Stride 2, VALID → 2x2**
```
[[0 0]
 [0 0]]
```

**Stride 2, SAME → 3x3**
```
[[  4   2  -6]
 [-10   0 -16]
 [-46 -28 -56]]
```

**Observations:**
- **VALID** means no padding. The kernel only goes where it fits completely inside the input, so the output size is (5 - 3) / stride + 1: 3x3 with stride 1 and 2x2 with stride 2.
- **SAME** adds zero padding around the border so that the output size is the input size divided by the stride, rounded up: 5x5 with stride 1 and 3x3 with stride 2.
- **Stride 2** skips every other position, so the stride-2 SAME output is exactly every second row and column of the stride-1 SAME output.
- The VALID outputs are all zeros. This is correct, not a bug. The Laplacian measures how much the "slope" changes, and this input goes up at a constant rate (+1 to the right, +5 going down). So for every inside pixel, up + down + left + right = 4 × centre, and the result is 0. The only non-zero values appear in the SAME outputs at the borders, where the zero padding breaks the pattern.

---

## Q4. CNN Feature Extraction with Filters and Pooling

### Task 1: Edge detection with Sobel filters

The assignment allows any sample image, so the script draws one with OpenCV: a rectangle, a circle, a triangle and some text. You can also pass your own image, e.g. `python q4_task1_sobel_edges.py photo.jpg`. The image is loaded in grayscale and filtered with the two Sobel kernels from the assignment using `cv2.filter2D`. The results are stored as 64-bit floats so negative edges aren't cut off, and then converted to absolute values for display.

![Sobel edges](outputs/q4_sobel_edges.png)

- **Sobel X** responds to changes from left to right, so it finds **vertical edges**. Only the left and right sides of the rectangle show up.
- **Sobel Y** responds to changes from top to bottom, so it finds **horizontal edges**. Only the top and bottom of the rectangle show up, as well as the base of the triangle.
- The circle and the slanted sides of the triangle appear in both, because they have both horizontal and vertical change. The circle is brightest in Sobel X on its left and right sides, and brightest in Sobel Y at the top and bottom.

### Task 2: Max pooling and average pooling

A random 4x4 matrix (whole numbers 0-9) is pooled with Keras `MaxPooling2D` and `AveragePooling2D` with a 2x2 window. Each one splits the matrix into four 2x2 blocks.

```
Original 4x4 matrix:
[[7. 9. 1. 6.]
 [2. 4. 3. 3.]
 [1. 1. 2. 0.]
 [1. 1. 0. 8.]]

Max pooled (2x2):
[[9. 6.]
 [1. 8.]]

Average pooled (2x2):
[[5.5  3.25]
 [1.   2.5 ]]
```

For example, the top-left block is 7, 9, 2 and 4, so max pooling gives 9 and average pooling gives (7+9+2+4)/4 = 5.5. Max pooling keeps the strongest feature in each region, which is why it's the usual choice in CNNs. Average pooling gives a smoother summary but can weaken strong features. In the bottom-right block, for example, the single 8 becomes 2.5.

---

## Q5. Implementing CNN Architectures

### Task 1: Simplified AlexNet

The model is built with the layers listed in the assignment, with a 227x227x3 input and 10 output classes. The assignment doesn't give padding for conv layers 2-5, so I used `padding="same"` for them, as in the original AlexNet.

| Layer | Output shape | Parameters |
|---|---|---|
| Conv2D 96, 11x11, stride 4 | 55 x 55 x 96 | 34,944 |
| MaxPooling 3x3, stride 2 | 27 x 27 x 96 | 0 |
| Conv2D 256, 5x5 | 27 x 27 x 256 | 614,656 |
| MaxPooling 3x3, stride 2 | 13 x 13 x 256 | 0 |
| Conv2D 384, 3x3 | 13 x 13 x 384 | 885,120 |
| Conv2D 384, 3x3 | 13 x 13 x 384 | 1,327,488 |
| Conv2D 256, 3x3 | 13 x 13 x 256 | 884,992 |
| MaxPooling 3x3, stride 2 | 6 x 6 x 256 | 0 |
| Flatten | 9216 | 0 |
| Dense 4096 + Dropout 0.5 | 4096 | 37,752,832 |
| Dense 4096 + Dropout 0.5 | 4096 | 16,781,312 |
| Dense 10 (softmax) | 10 | 40,970 |
| **Total** | | **58,322,314** |

About 94% of the parameters are in the two big Dense layers. The conv layers only have about 3.7 million parameters combined. This is why AlexNet needs heavy dropout, and why later architectures moved away from big fully connected layers.

### Task 2: Residual block and ResNet

`residual_block(input_tensor, filters)` applies two 3x3 Conv2D layers with 64 filters. The first has ReLU. The output of the second is **added to the block's input** (the skip connection), and then the second ReLU is applied, so the input is added before the activation as the assignment asks. Both convs use `padding="same"` so the shapes match for the addition.

The model: Input 32x32x3 → Conv2D(64, 7x7, stride 2) → residual block → residual block → Flatten → Dense(128) → Dense(10, softmax). It is built with the Keras functional API, because a skip connection can't be expressed in a simple Sequential stack.

I used a 32x32 input (CIFAR-10 size). The assignment has no pooling before Flatten, so with a 224x224 input the Dense layer alone would need about 100 million weights.

| Layer | Output shape | Parameters | Connected to |
|---|---|---|---|
| Input | 32 x 32 x 3 | 0 | |
| Conv2D 64, 7x7, stride 2 | 16 x 16 x 64 | 9,472 | input |
| Conv2D 64, 3x3 (block 1) | 16 x 16 x 64 | 36,928 | conv2d |
| Conv2D 64, 3x3 (block 1) | 16 x 16 x 64 | 36,928 | conv2d_1 |
| **Add** | 16 x 16 x 64 | 0 | conv2d_2, **conv2d** (skip) |
| ReLU | 16 x 16 x 64 | 0 | add |
| Conv2D 64, 3x3 (block 2) | 16 x 16 x 64 | 36,928 | activation |
| Conv2D 64, 3x3 (block 2) | 16 x 16 x 64 | 36,928 | conv2d_3 |
| **Add** | 16 x 16 x 64 | 0 | conv2d_4, **activation** (skip) |
| ReLU | 16 x 16 x 64 | 0 | add_1 |
| Flatten | 16384 | 0 | |
| Dense 128 | 128 | 2,097,280 | |
| Dense 10 (softmax) | 10 | 1,290 | |
| **Total** | | **2,255,754** | |

The "Connected to" column in the summary shows the skip connections: each Add layer takes two inputs, the output of the block's convs and the block's original input.

**AlexNet vs ResNet:** AlexNet is a plain stack of layers, where each layer only sees the output of the layer right before it. Stacking many more layers like that makes training harder, because gradients fade as they travel back through the network. ResNet's skip connections give the gradient a direct path back, which is what made networks with 100+ layers possible. They also mean a block can easily learn to just pass its input through if extra layers don't help.
