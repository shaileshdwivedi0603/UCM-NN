# CS5720 Neural Networks and Deep Learning - Home Assignment 4

University of Central Missouri, Fall 2026

- **Name:** Shailesh Dhar Dwivedi
- **Student ID:** 700767923
- **Email:** sxd79230@ucmo.edu

## Files

- `README.md` - this file, with all written answers and calculations
- `part2_q1_nlp_preprocessing.py` - Part II Q1, tokenization, stopword removal and stemming with NLTK
- `part2_q2_scaled_dot_product_attention.py` - Part II Q2, scaled dot-product attention in NumPy
- `calculations.py` - repeats the Part I Q2 and Part III hand calculations in NumPy to check them

## How to run

I used Python 3.12 on Windows.

```
cd Home-Assignment-4
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python part2_q1_nlp_preprocessing.py
python part2_q2_scaled_dot_product_attention.py
python calculations.py
```

All three finish in a couple of seconds. The first run of Q1 downloads NLTK's tokenizer model and word lists (a few MB).

---

# Part I - Short Answer

## Question 1 - Sequence-to-Sequence Models and Attention

**(a)** The **encoder** reads the source sentence (for example English) one word at a time and compresses its meaning into hidden states. In the basic model, its final hidden state becomes the "context vector". The **decoder** takes that context and generates the translation (for example French) one word at a time. Each word it produces is based on the context and on the words it has already generated. Splitting the model like this means the input and output sentences can have different lengths and word orders.

**(b)** In a traditional model, the whole source sentence has to be squeezed into one fixed-length vector, whether it's 3 words or 50. That vector becomes a bottleneck: a long sentence has more information than fits in it, so details get lost. The words at the start of the sentence are affected most, because they were read longest ago and have been overwritten by later words in the RNN's memory. That's why translation quality drops sharply as sentences get longer.

**(c)** With attention, the decoder doesn't rely on one vector. At every step it can look back at **all of the encoder's hidden states**, one for each source word. It scores how relevant each source word is to the word it's about to generate, turns the scores into weights with softmax, and builds a fresh context vector as the weighted sum of the encoder states. So when translating a particular word, the decoder can focus directly on the source words that matter for it, no matter how long the sentence is. The attention weights also show which source words it focused on.

## Question 2 - Attention Mechanisms

**(a)** **Hard attention** picks exactly one position to focus on, either sampled or chosen with argmax. **Soft attention** gives every position a weight between 0 and 1 (from softmax) and takes a weighted average of all of them. Soft attention is easier to train because softmax and the weighted sum are smooth, differentiable functions, so gradients flow straight through them with normal backpropagation. Hard attention involves a discrete choice, which has no useful gradient, so it needs harder methods like reinforcement learning (REINFORCE) or sampling tricks, and these tend to be noisy and slow.

**(b)** Dot-product scores, eᵢ = sᵀhᵢ, with s = [1, 0]:

- e₁ = [1, 0]·[1, 0] = 1×1 + 0×0 = **1**
- e₂ = [1, 0]·[0, 1] = 1×0 + 0×1 = **0**
- e₃ = [1, 0]·[1, 1] = 1×1 + 0×1 = **1**

**(c)** Softmax: αᵢ = exp(eᵢ) / Σ exp(eⱼ)

- exp(1) = 2.718, exp(0) = 1, exp(1) = 2.718, so the sum = 6.437
- α₁ = 2.718 / 6.437 = **0.422**
- α₂ = 1 / 6.437 = **0.155**
- α₃ = 2.718 / 6.437 = **0.422**

Context vector: c = α₁h₁ + α₂h₂ + α₃h₃

- c = 0.422·[1, 0] + 0.155·[0, 1] + 0.422·[1, 1]
- first value = 0.4223 + 0 + 0.4223 = 0.845
- second value = 0 + 0.1554 + 0.4223 = 0.578
- **c = [0.845, 0.578]**

(I used the unrounded weights for the sum; `calculations.py` confirms these numbers.)

## Question 3 - Self-Attention in Transformers

**(a)** Self-attention means every word in a sequence attends to every other word **in the same sequence**, including itself, to build a new representation of itself based on context. In traditional Seq2Seq attention, the queries come from the decoder and the keys/values come from the encoder, so it connects two different sequences (the target and the source). In self-attention, the queries, keys and values all come from the same sequence. That lets the model relate the words of one sentence to each other, with no RNN needed.

**(b)** Each word's embedding is multiplied by three learned weight matrices to get:
- **Query (Q):** what this word is looking for, like a search question.
- **Key (K):** what this word contains, which other words' queries are matched against. The score between two words is their query·key dot product.
- **Value (V):** the information this word actually passes on. After softmax turns the scores into weights, the output for a word is the weighted sum of all the value vectors.

It works a bit like searching a library: the query is your search, the keys are the book titles you compare it against, and the values are the contents of the books you end up reading.

**(c)** In self-attention, every word is connected directly to every other word in a single step, so the "distance" between any two words is always 1. In an RNN, information has to travel through every word in between and fades along the way. Example: in "The **animal** didn't cross the street because **it** was too tired", the word "it" can give a high attention weight to "animal" directly, even though several words separate them. That's how the model works out that "it" means the animal and not the street. (If the sentence ended "because it was too wide", the attention would shift to "street".)

## Question 4 - Multi-Head Attention

**(a)** Multi-head attention runs several self-attention operations ("heads") in parallel. Each head has its own Q, K and V weight matrices. With only one head, each word gets one set of attention weights, so all the different kinds of relationships get averaged together. Multiple heads let the model pay attention to different things at the same time. For example, one head might track grammar (subject and verb), another might link pronouns to the nouns they refer to, and another might focus on nearby words. The result is a richer representation for about the same cost as one big head.

**(b)** Head dimension = embedding dimension / number of heads = 512 / 8 = **64**. So each head works with 64-dimensional query, key and value vectors.

**(c)** The outputs of all the heads are **concatenated** side by side: 8 heads × 64 = a 512-dimensional vector for each word. That vector is multiplied by one more learned weight matrix (W^O, 512 × 512) to mix the information from the different heads together, and the result is the final multi-head attention output.

## Question 5 - Transformer Architecture

**(a)** Self-attention by itself doesn't know about word order. It treats the input as a set, so "dog bites man" and "man bites dog" would give the same attention scores. RNNs get order for free because they read one word at a time, but Transformers process all words at once. Positional encodings fix this by adding a vector to each word embedding that depends on the word's position. The original paper uses sine and cosine waves of different frequencies. This tells the model each word's **absolute position**, and because of how the waves are built, it can also work out the **relative distance** between words.

**(b)** Masked self-attention is self-attention where each position can only attend to itself and the positions **before** it. Scores for future positions are set to −∞ before the softmax, so their weights become 0. This is needed because the decoder generates text left to right, one word at a time. During training, the whole target sentence is fed in at once to make training faster, so without the mask, a position could just look at the next word, which is the answer it's supposed to predict. The model would learn to copy instead of predict, and then it would fail at real generation time, when future words don't exist yet. The mask keeps training consistent with how the model is actually used.

**(c)** An **RNN** processes a sequence step by step, and each hidden state depends on the previous one, so the steps can't run in parallel and training on long sequences is slow. A **Transformer** processes all positions at once with matrix operations, so training is highly parallel and fast on GPUs.
- **Advantage:** much faster training thanks to parallelism, plus direct connections between any two words, which handles long-range dependencies better than an RNN's fading memory.
- **Limitation:** during autoregressive generation, a Transformer still has to produce **one token at a time**, because each new token depends on all the previous ones. Self-attention also looks at every earlier token, so the cost of each step grows with the length of the text, and the total cost grows quadratically. Caching keys and values (a "KV cache") helps, but generation can't be parallelised the way training can.

---

# Part II - Programming

## Q1 - NLP Preprocessing Pipeline

`part2_q1_nlp_preprocessing.py` has a function `preprocess(sentence)` that:
1. **Tokenizes** with NLTK's `word_tokenize`, which also splits the full stop off "Siri".
2. **Removes stopwords** using NLTK's English stopword list (compared in lowercase) and drops punctuation tokens.
3. **Stems** each remaining word with the `PorterStemmer`.

**Output:**

```
1. Original Tokens:
   ['NLP', 'techniques', 'are', 'used', 'in', 'virtual', 'assistants', 'like', 'Alexa', 'and', 'Siri', '.']

2. Tokens Without Stopwords:
   ['NLP', 'techniques', 'used', 'virtual', 'assistants', 'like', 'Alexa', 'Siri']

3. Stemmed Words:
   ['nlp', 'techniqu', 'use', 'virtual', 'assist', 'like', 'alexa', 'siri']
```

"are", "in" and "and" were removed as stopwords, and "." was removed as punctuation. "like" stays because it isn't in NLTK's stopword list. In the stemmed output, "techniqu" isn't a real word: the Porter stemmer cuts endings by rule without checking a dictionary. It also lowercases everything.

### Short answers

**1. Stemming vs lemmatization:** **Stemming** chops off word endings using simple rules, without understanding the word. It's fast, but the result may not be a real word. **Lemmatization** uses a dictionary and the word's part of speech to return the proper base form (the lemma), which is always a real word. It's slower but more accurate. For **"running"**, both give "run": the stemmer removes "-ning" and the lemmatizer (as a verb) looks up "run". The difference shows up with other words, and the script prints a few examples. "ran" stays "ran" with the stemmer but becomes "run" with the lemmatizer, "better" becomes "good" only with the lemmatizer (as an adjective), and "studies" becomes "studi" with the stemmer but "study" with the lemmatizer.

**2. Removing stopwords:** It's **useful** when the meaning depends on the topic words and not on grammar, for example in document classification, search/information retrieval, topic modelling, or TF-IDF and bag-of-words features. Words like "the" and "is" appear everywhere, so they add noise and make the vocabulary bigger without helping to tell documents apart. Removing them makes models smaller and faster. It can be **harmful** when those small words carry meaning. In **sentiment analysis**, "not" is a stopword, so "this movie is not good" becomes "movie good" and the meaning flips. It also hurts tasks that need full sentences, like machine translation, question answering ("to be or not to be" would disappear completely) and text generation. Modern Transformer models usually keep all the words for exactly this reason.

## Q2 - Scaled Dot-Product Attention

`part2_q2_scaled_dot_product_attention.py` implements softmax(QKᵀ / √d) V in NumPy, printing each step.

- QKᵀ = [[2, 0], [0, 2]]. Each query matches its own key (1+1 = 2) and doesn't match the other one (0).
- d = 4 (the key dimension), so √d = 2 and the scaled scores are [[1, 0], [0, 1]].
- Softmax of [1, 0] = [e/(e+1), 1/(e+1)] = [0.7311, 0.2689].

**1. Attention weights (after softmax):**
```
[[0.7311 0.2689]
 [0.2689 0.7311]]
```

**2. Final output:**
```
[[2.0758 3.0758 4.0758 5.0758]
 [3.9242 4.9242 5.9242 6.9242]]
```

For example, the first row is 0.7311 × [1, 2, 3, 4] + 0.2689 × [5, 6, 7, 8]. Each query mostly takes the value of its matching key, mixed with a bit of the other one.

### Short answers

**1. Why divide by √d:** If the query and key values are roughly independent with mean 0 and variance 1, their dot product is a sum of d terms, so its variance grows with d (its spread grows like √d). With large dimensions like d = 64 or 512, the scores get very large, and softmax of large numbers is almost one-hot: one weight close to 1 and the rest close to 0. In that region softmax is "saturated" and its gradients are close to zero, so the model learns very slowly. Dividing by √d brings the scores back to a variance of about 1, whatever the dimension. That keeps softmax in a range where the gradients are useful and training stays stable.

**2. How self-attention helps understand relationships:** Every word computes an attention score with every other word in the sentence, and then rebuilds its own representation as a weighted mix of the words that are most relevant to it. So each word's new vector contains information about its context. For example, "bank" ends up with a different representation in "river bank" than in "bank account", and a pronoun like "it" absorbs information from the noun it refers to. This happens in one step for all pairs of words, however far apart they are, so long-range relationships are just as easy to capture as nearby ones. The attention weights also show which words the model connected.

---

# Part III - Calculation

## Question 1 - Self-Attention Calculation, Step by Step

> The assignment refers to the numerical example from class without listing its numbers. I used the standard example that matches the description (three 4-dimensional inputs, fixed 4×3 key/query/value weight matrices, unscaled dot-product attention, softmax rounded to one decimal).

**Inputs:**
- x₁ = [1, 0, 1, 0]
- x₂ = [0, 2, 0, 2]
- x₃ = [1, 1, 1, 1]

**Weight matrices:**
```
W_key =   [[0, 0, 1],     W_query = [[1, 0, 1],     W_value = [[0, 2, 0],
           [1, 1, 0],                [1, 0, 0],                [0, 3, 0],
           [0, 1, 0],                [0, 0, 1],                [1, 0, 3],
           [1, 1, 0]]                [0, 1, 1]]                [1, 1, 0]]
```

**Step 1 - Keys (k = x · W_key)**
- k₁ = [1,0,1,0] · W_key = row 1 + row 3 = [0,0,1] + [0,1,0] = **[0, 1, 1]**
- k₂ = [0,2,0,2] · W_key = 2×(row 2 + row 4) = 2×([1,1,0] + [1,1,0]) = **[4, 4, 0]**
- k₃ = [1,1,1,1] · W_key = sum of all rows = **[2, 3, 1]**

**Step 2 - Values (v = x · W_value)**
- v₁ = row 1 + row 3 = [0,2,0] + [1,0,3] = **[1, 2, 3]**
- v₂ = 2×(row 2 + row 4) = 2×([0,3,0] + [1,1,0]) = **[2, 8, 0]**
- v₃ = sum of all rows = **[2, 6, 3]**

**Step 3 - Query for input 3 (q₃ = x₃ · W_query)**
- q₃ = [1,1,1,1] · W_query = sum of all rows = [1,0,1] + [1,0,0] + [0,0,1] + [0,1,1] = **[2, 1, 3]**

**Step 4 - Attention scores (unscaled dot products, q₃ · kᵢ)**
- q₃ · k₁ = [2,1,3]·[0,1,1] = 0 + 1 + 3 = **4**
- q₃ · k₂ = [2,1,3]·[4,4,0] = 8 + 4 + 0 = **12**
- q₃ · k₃ = [2,1,3]·[2,3,1] = 4 + 3 + 3 = **10**

**Step 5 - Softmax, then round to one decimal place**
- softmax([4, 12, 10]) = [0.0003, 0.8805, 0.1192]
- rounded: **[0.0, 0.9, 0.1]**

**Step 6 - Multiply each value by its weight**
- 0.0 × [1, 2, 3] = [0.0, 0.0, 0.0]
- 0.9 × [2, 8, 0] = [1.8, 7.2, 0.0]
- 0.1 × [2, 6, 3] = [0.2, 0.6, 0.3]

**Step 7 - Add them up**
- [0.0 + 1.8 + 0.2, 0.0 + 7.2 + 0.6, 0.0 + 0.0 + 0.3]

**New representation of input 3 = [2.0, 7.8, 0.3]**

Input 3's query matches input 2's key most strongly (score 12), so the output is mostly input 2's value [2, 8, 0], plus a little of its own value. `calculations.py` gives the same numbers.
