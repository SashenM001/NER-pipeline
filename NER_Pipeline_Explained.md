# NER Pipeline for Disease Recognition — Full Explanation

## What Is This Assignment About?

You're building a system that reads biomedical text (from PubMed articles) and **automatically identifies disease names** in it. This is called **Named Entity Recognition (NER)**.

For example, given the sentence:

> "patients with diabetes mellitus were treated"

Your system should tag each word:

| Token    | Tag       |
|----------|-----------|
| patients | O         |
| with     | O         |
| diabetes | B-Disease |
| mellitus | I-Disease |
| were     | O         |
| treated  | O         |

---

## The BIO Tagging Scheme

BIO stands for **Begin, Inside, Outside**. It's a simple way to mark which words are part of an entity and which aren't.

- **B-Disease** = This word is the **beginning** of a disease name
- **I-Disease** = This word is **inside** (continuing) a disease name
- **O** = This word is **outside** — not a disease

Why do we need B and I? Because disease names can be multiple words. Without B/I, we couldn't tell where one disease ends and another begins.

Example: "patients with **heart failure** and **diabetes**"

| Token    | Tag       | Why?                                    |
|----------|-----------|------------------------------------------|
| patients | O         | Not a disease                            |
| with     | O         | Not a disease                            |
| heart    | B-Disease | Start of "heart failure"                 |
| failure  | I-Disease | Continuation of "heart failure"          |
| and      | O         | Not a disease                            |
| diabetes | B-Disease | Start of "diabetes" (a new, separate disease) |

If we just used "Disease" without B/I, we couldn't tell if "heart failure" was one disease or two separate diseases.

---

## The Dataset: BC5CDR

The data comes from 1,500 PubMed articles, already split into:

- **train.txt** (4,560 sentences) — we train our model on this
- **val.txt** — we use this to tune our model and avoid overfitting
- **test.txt** — we use this for the final evaluation (F1 score)

The format is simple: one word per line, tab-separated from its tag. Blank lines separate sentences.

**Important stat**: 94% of tokens are "O" (not a disease). Only 3.5% are B-Disease and 2.5% are I-Disease. This means diseases are rare in the text — our model needs to be good at finding needles in a haystack.

---

## The Pipeline: What We're Building

Our NLP pipeline has 4 stages:

```
Raw Text → [Tokenizer] → [Embedding] → [BiLSTM] → [CRF] → Predicted Tags
```

Let me explain each stage.

---

## Stage 1: Tokenization

**What is tokenization?** It's splitting text into smaller pieces (tokens). The question is: how do you split?

### Tokenizer 1: Whitespace Tokenizer

The simplest approach — just split on spaces.

"heart failure is common" → ["heart", "failure", "is", "common"]

**Pros**: Simple, fast, predictable.
**Cons**: Doesn't handle punctuation well. "heart." would stay as one token including the period.

### Tokenizer 2: NLTK Tokenizer

Uses rules from linguistics to split text more intelligently.

"Parkinson's disease" → ["Parkinson", "'s", "disease"]

**Pros**: Handles punctuation, contractions, abbreviations.
**Cons**: Rule-based, might not work well for unusual biomedical terms.

### Tokenizer 3: Hugging Face BPE/WordPiece

**Subword tokenization** — this is fundamentally different. Instead of splitting at word boundaries, it splits words into smaller pieces (subwords).

"cardiomyopathy" → ["cardio", "##myo", "##pathy"]

The "##" means "this piece is a continuation of the previous piece, not a new word."

**How does it decide where to split?** It learns from data! BPE (Byte Pair Encoding) starts with individual characters and progressively merges the most common pairs. Common words stay whole; rare words get split into known pieces.

**Pros**: Can handle any word (even misspellings or rare medical terms) because it breaks unknown words into known subwords. Never has "out of vocabulary" problems.
**Cons**: One original word might become multiple tokens, so we need to align the tags carefully (only the first subword gets the real tag; the rest get ignored during evaluation).

**Why does the tokenizer matter for NER?** Different tokenizers create different sequences. If a tokenizer splits "cardiomyopathy" into 3 pieces, the model sees 3 tokens instead of 1. This changes what the model learns and how well it can recognize entities.

---

## Stage 2: Embeddings

**What is an embedding?** It's a way to represent a word as a list of numbers (a vector). Computers can't understand words directly — they need numbers. The goal is to make similar words have similar numbers.

For example, "heart" and "cardiac" should have similar vectors because they mean similar things.

### Embedding 1: Word2Vec

**The idea**: "You can understand a word by the company it keeps."

Word2Vec trains a small neural network on a task: given a word, predict the words around it (or vice versa). After training, the hidden layer weights become the word embeddings.

Example: In medical text, "cardiac" often appears near "arrest", "failure", "disease". So does "heart". So Word2Vec learns that "cardiac" ≈ "heart".

**We use**: Pre-trained Word2Vec on biomedical text (PubMed), so it already knows medical vocabulary.

**Limitation**: Each word gets ONE fixed vector regardless of context. "Cold" (temperature) and "cold" (the disease) get the same vector.

### Embedding 2: GloVe (Global Vectors)

**The idea**: Similar to Word2Vec but uses a different method. Instead of prediction, GloVe builds a big table of "how often does word A appear near word B" for every pair of words, then factorizes this table to get vectors.

Think of it like: Word2Vec looks at local windows around each word. GloVe looks at the global statistics across the entire text.

**Result**: Very similar to Word2Vec in practice. Both give fixed vectors per word.

### Embedding 3: FastText

**The idea**: Word2Vec but with a twist — it also looks at **subword information** (character n-grams).

The word "cardiology" would be represented not just as itself, but also using pieces like "car", "ard", "rdi", "dio", "iol", "olo", "log", "ogy".

**Why this matters**: If your model has never seen "cardiomyopathy" during training but has seen "cardio" and "myopathy" in other words, FastText can still give a reasonable vector for it by combining the subword vectors.

**Key advantage over Word2Vec/GloVe**: Can handle out-of-vocabulary (OOV) words — words it's never seen before. This is very valuable for biomedical text where there are tons of rare medical terms.

### Embedding 4: ELMo (Embeddings from Language Models)

**The big shift**: ELMo gives **context-dependent** embeddings.

Word2Vec/GloVe/FastText: "cold" always gets the same vector.
ELMo: "cold" in "I have a cold" gets a DIFFERENT vector than "cold" in "cold weather."

**How?** ELMo runs the entire sentence through a deep bidirectional LSTM language model. The embedding for each word is a combination of the hidden states at each layer.

- Layer 1 captures syntax (grammar)
- Layer 2 captures semantics (meaning)
- The combination captures both

**Why this matters for NER**: Context is everything. "ACE" could be the card game or "ACE inhibitor" (a drug). ELMo can tell the difference based on surrounding words.

### Embedding 5: BERT (Bidirectional Encoder Representations from Transformers)

**The most powerful approach.** BERT uses the Transformer architecture (not LSTMs like ELMo) and is pre-trained on massive text with two tasks:

1. **Masked Language Model**: Randomly hide 15% of words, make the model predict them. This forces BERT to understand context from BOTH directions simultaneously.
2. **Next Sentence Prediction**: Given two sentences, predict if the second follows the first.

**Key differences from ELMo**:
- ELMo processes left-to-right and right-to-left separately, then combines. BERT looks at ALL words simultaneously (true bidirectional).
- BERT uses Transformers (attention mechanism) instead of LSTMs, which can capture longer-range dependencies.
- BERT uses WordPiece tokenization built-in.

**For our assignment**: We use BioBERT — a BERT model specifically pre-trained on biomedical text. It knows medical vocabulary better than general BERT.

### Summary: Evolution of Embeddings

```
Word2Vec/GloVe   →  FastText      →  ELMo         →  BERT
(fixed vectors)     (+ subwords)     (+ context)     (+ deep context + attention)
Simple              Better OOV       Contextual      Best performance
```

---

## Stage 3: BiLSTM (Bidirectional Long Short-Term Memory)

### What is an LSTM?

A regular neural network sees each word independently. But in NER, context matters: knowing the previous words helps predict the current tag.

An **LSTM** (Long Short-Term Memory) is a type of recurrent neural network that processes words one by one, left to right, while maintaining a "memory" of what it has seen before.

Think of it like reading a sentence from left to right and remembering what you've read so far. When you reach "failure" and you remember seeing "heart" just before it, you can guess it's part of "heart failure" (a disease).

### Why "Bidirectional"?

A regular LSTM only reads left-to-right. But sometimes you need future context too.

Example: "The patient developed **renal** failure"

When processing "renal", a left-to-right LSTM doesn't yet know that "failure" comes next. But knowing "failure" follows "renal" is crucial — "renal failure" is a disease, but "renal" alone might not be.

A **BiLSTM** runs TWO LSTMs:
- One reads left → right (forward)
- One reads right → left (backward)

Then it combines both outputs. Now when processing "renal", the model has seen both "patient developed" (from the forward pass) AND "failure" (from the backward pass). It has full context in both directions.

---

## Stage 4: CRF (Conditional Random Field)

### The Problem with Softmax

Without CRF, the model classifies each token independently using softmax. This can produce invalid tag sequences like:

**I-Disease, I-Disease** (no B-Disease to start!)
**O, I-Disease** (can't continue a disease that never started)

### How CRF Fixes This

CRF adds a **transition matrix** that learns which tag transitions are valid:

- B-Disease → I-Disease: ✅ High score (diseases continue)
- O → I-Disease: ❌ Low score (can't start inside)
- I-Disease → B-Disease: ✅ OK (new disease starts)
- B-Disease → O: ✅ OK (single-word disease)

Instead of classifying each token independently, CRF finds the **best sequence of tags for the entire sentence** considering both the BiLSTM predictions AND the transition scores.

It's like: "Sure, the BiLSTM thinks this word might be I-Disease, but the previous word was O, so that transition is unlikely. Let me find a better overall sequence."

---

## Evaluation: F1 Score

We use the **entity-level F1 score** (via the `seqeval` library), which considers a disease correctly identified only if the ENTIRE entity span is exactly right.

Example: If the true entity is "heart failure" (B-Disease, I-Disease) and your model predicts "heart" as B-Disease but misses "failure" → that counts as **wrong** (no partial credit).

**F1 = 2 × (Precision × Recall) / (Precision + Recall)**

- **Precision**: Of all disease spans your model predicted, how many were correct?
- **Recall**: Of all true disease spans, how many did your model find?
- **F1**: The harmonic mean — balances both.

---

## What We're Comparing

We test **15 combinations**: 5 embeddings × 3 tokenizers, all using the same BiLSTM + CRF architecture.

| Embedding | Whitespace | NLTK | BPE/WordPiece |
|-----------|-----------|------|---------------|
| Word2Vec  | ✓         | ✓    | ✓             |
| GloVe     | ✓         | ✓    | ✓             |
| FastText  | ✓         | ✓    | ✓             |
| ELMo      | ✓         | ✓    | ✓             |
| BERT      | ✓         | ✓    | ✓             |

**Expected insights**:
- BERT should perform best (contextual + deep)
- FastText should handle rare medical terms better than Word2Vec/GloVe
- BPE/WordPiece tokenizer should help with out-of-vocabulary words
- The tokenizer matters less than the embedding, but the combination matters

---

## Notebook Structure

The notebook is organized as follows:

1. **Setup** — Install packages, set device (GPU/CPU)
2. **Data Loading** — Read the dataset, build vocabulary
3. **Tokenizers** — Implement all 3 tokenizers with tag alignment
4. **Embeddings** — Load/train all 5 embedding methods
5. **Model** — BiLSTM + CRF architecture
6. **Training Loop** — Train and validate
7. **Run All 15 Combinations** — Automated pipeline
8. **Results** — F1 score table and analysis

**Estimated runtime on Google Colab (with GPU)**:
- Word2Vec/GloVe/FastText combinations: ~5-10 min each
- ELMo combinations: ~15-20 min each
- BERT combinations: ~10-15 min each
- Total: ~2-3 hours

---

## How to Run

1. Upload `train.txt`, `test.txt`, and `val.txt` to your Google Drive
2. Open the notebook in Google Colab
3. Go to Runtime → Change runtime type → Select **GPU**
4. Run all cells in order
5. The final cell will display the results table
