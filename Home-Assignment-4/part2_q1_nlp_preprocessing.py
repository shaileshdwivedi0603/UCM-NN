# CS5720 Home Assignment 4 - Part II, Q1: NLP preprocessing pipeline
# Shailesh Dhar Dwivedi (700767923)
#
# A basic preprocessing pipeline with NLTK:
#   1. tokenize the sentence into words (and punctuation)
#   2. remove common English stopwords
#   3. stem each remaining word to its root form
# The result of each step gets printed so you can see what changed.

import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# NLTK keeps its tokenizer model and word lists as separate downloads. These
# lines fetch them the first time the script runs. After that they're already
# on disk and nothing gets downloaded again.
nltk.download("punkt", quiet=True)       # tokenizer model (older NLTK versions)
nltk.download("punkt_tab", quiet=True)   # tokenizer model (newer NLTK versions)
nltk.download("stopwords", quiet=True)   # lists of common words for many languages


def preprocess(sentence):
    # ---- Step 1: tokenization ----
    # word_tokenize splits the sentence into separate tokens. It's smarter than
    # sentence.split(): the full stop gets split off from "Siri" and becomes its
    # own token, instead of staying stuck to the word as "Siri.".
    tokens = word_tokenize(sentence)
    print("1. Original Tokens:")
    print("  ", tokens)

    # ---- Step 2: stopword removal ----
    # NLTK's English stopword list has about 200 very common words ("the", "in",
    # "are", "and", ...) that show up in almost every sentence and don't say much
    # about the topic. The list is all lowercase, so I lowercase each token before
    # checking it. I also drop punctuation tokens like ".", since the task says
    # only meaningful words should remain.
    stop_words = set(stopwords.words("english"))
    filtered = [t for t in tokens
                if t.lower() not in stop_words and t not in string.punctuation]
    print("\n2. Tokens Without Stopwords:")
    print("  ", filtered)

    # ---- Step 3: stemming ----
    # The Porter stemmer chops word endings off using a set of rules, e.g.
    # "techniques" -> "techniqu" and "assistants" -> "assist". It doesn't check
    # a dictionary, so the stem isn't always a real word. It also lowercases
    # everything, which is why "NLP" comes out as "nlp".
    stemmer = PorterStemmer()
    stemmed = [stemmer.stem(t) for t in filtered]
    print("\n3. Stemmed Words:")
    print("  ", stemmed)

    return tokens, filtered, stemmed


sentence = "NLP techniques are used in virtual assistants like Alexa and Siri."
print("Sentence:", sentence, "\n")
preprocess(sentence)

# ---- Extra, for the short-answer question: stemming vs lemmatization on "running" ----
# Lemmatization uses a dictionary (WordNet) and the word's part of speech to find
# the proper base word (the lemma). Stemming just cuts endings off by rule.
nltk.download("wordnet", quiet=True)
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
print("\nStemming vs lemmatization:")
for word in ["running", "runs", "ran", "better", "studies"]:
    # pos="v" tells the lemmatizer to treat the word as a verb. For "better" I
    # use "a" (adjective) so it can map it to "good".
    pos = "a" if word == "better" else "v"
    print(f"  {word:<8} stem = {stemmer.stem(word):<7} lemma = {lemmatizer.lemmatize(word, pos=pos)}")
