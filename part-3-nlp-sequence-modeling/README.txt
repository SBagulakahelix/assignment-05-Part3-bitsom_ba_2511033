# Part 3: NLP and Sequence Modeling

This folder contains the code and results for building a Natural Language Processing (NLP) pipeline to classify customer support tickets by sentiment.

## Task 1: Dataset Understanding
* **Total Records:** 1,500 customer support messages.
* **Target Labels:** `neutral` (524), `negative` (497), and `positive` (479).
* **Text Length:** The messages are quite short, averaging 12.72 words per ticket.
* **Distribution:** The dataset is beautifully balanced, preventing class bias during training.

## Task 2: Text Preprocessing
Before feeding the text to a model, the data was standardized:
1. **Lowercasing & Cleaning:** Removed all punctuation and numbers, converting everything to lowercase.
2. **Tokenization:** Converted words into numerical integer IDs, resulting in a unique vocabulary of 182 words.
3. **Padding:** All sequences were padded with zeros to ensure a uniform length of 25 tokens.

## Task 3: Text Vectorization
* **Method Used:** TF-IDF (Term Frequency-Inverse Document Frequency).
* **Why Vectorize?:** Machine learning and deep learning models are fundamentally mathematical engines. They cannot read or calculate raw text strings like "refund" or "angry". Vectorization maps these words into numerical arrays, allowing the algorithms to perform mathematical operations, calculate weights, and find statistical patterns.

## Task 4: Baseline Model
A traditional Machine Learning approach was used as a baseline:
* **Algorithm:** Logistic Regression (using the TF-IDF matrix).
* **Results:** The model achieved **100% accuracy**. This flawless performance suggests the dataset is synthetic and highly cleanly separated. However, it proves the vectorization and pipeline are functioning perfectly.

---

## Task 5: Conceptual Sequence Model Architecture (LSTM)
While our baseline Logistic Regression model performed perfectly on this specific dataset, real-world customer support tickets are much more complex. Sarcasm, double negatives, and long-winded complaints require a model that can understand the *order* of words. If we were to deploy a deep learning model for this, an **LSTM (Long Short-Term Memory)** network would be ideal.

**Proposed LSTM Architecture:**
1. **Input Sequence:** The text is cleaned, tokenized, and padded to a fixed length of 25 words (represented as integer IDs). Shape: `[batch_size, 25]`.
2. **Embedding Layer:** Converts the sparse integer IDs into dense, meaningful vectors (e.g., 50 dimensions per word). This allows the model to understand that words like "bad" and "terrible" have similar mathematical meanings.
3. **Recurrent Layer (LSTM):** An LSTM layer with 64 units. Instead of looking at the whole sentence at once, it processes the sentence word-by-word from left to right. It maintains a "hidden state" (memory) to remember early context (e.g., remembering the word "not" at the beginning of the sentence when it reaches the word "good" at the end).
4. **Output Layer:** A Dense layer with 3 neurons (for Neutral, Negative, Positive) using a `softmax` activation function to output probabilities for each class.
5. **Loss Function:** `sparse_categorical_crossentropy` (since our classes are mutually exclusive).
6. **Evaluation Metric:** `Accuracy`.

---

## Task 6: Attention and Transformer Reflection

* **Why RNNs struggle with long-term dependencies:** Traditional Recurrent Neural Networks (RNNs) process data sequentially. As a sequence gets longer, the network suffers from the "vanishing gradient problem." By the time the RNN reaches the 50th word in a paragraph, the mathematical influence of the 1st word has faded away to almost zero, causing it to "forget" the earlier context.
* **How LSTMs help with memory:** Long Short-Term Memory networks (LSTMs) fix the RNN issue by introducing an internal "cell state" and a series of mathematical "gates" (Forget, Input, and Output gates). These gates act like a filter, allowing the network to explicitly choose which information is important enough to keep in memory and which can be safely forgotten.
* **What attention solves:** Even LSTMs struggle with paragraphs that are hundreds of words long. The Attention Mechanism solves this by allowing the model to look at the *entire* input sequence all at once. Instead of relying on a sequential memory chain, it dynamically assigns a "weight" (or focus) to the most relevant words in a sentence, regardless of how far apart they are.
* **Why Transformers are important:** Transformers threw away the sequential RNN/LSTM architecture entirely and rely *strictly* on Attention (specifically, "Self-Attention"). Because they don't have to read text word-by-word, they can process massive amounts of text in parallel across thousands of GPUs. This parallel processing speed and superior context understanding is what paved the way for modern Generative AI, including Large Language Models like GPT and Gemini.