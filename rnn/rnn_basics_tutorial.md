# RNN Basics — From Scratch

A beginner-friendly walkthrough of the core concepts behind character-level RNNs, based on the code in `rnn.py`.

---

## 1. Building the Vocabulary

```python
chars = sorted(set(text))
```

This line extracts all **unique characters** from `text` and sorts them.

- `set(text)` — removes all duplicate characters (sets only hold unique elements)
- `sorted(...)` — sorts them in ascending order (by Unicode/ASCII value)

For example, if `text = "hello"`, then `chars = ['e', 'h', 'l', 'o']`.

In a character-level RNN, this is used to build a vocabulary mapping so the model can encode/decode text as numeric inputs.

---

## 2. Character-to-Index Mappings

```python
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for ch, i in char_to_idx.items()}
```

These two lines create **lookup dictionaries** to convert between characters and their numeric indices.

**char_to_idx** — maps each character to a unique integer:

```python
# {'a': 0, 'b': 1, 'c': 2, ...}
```

**idx_to_char** — the reverse mapping (integer back to character):

```python
# {0: 'a', 1: 'b', 2: 'c', ...}
```

The second line just flips `char_to_idx` by swapping keys and values (`ch, i` becomes `i, ch`).

Together they form the vocabulary encoding/decoding layer — the model works with integer indices, and these dicts translate to/from actual characters.

---

## 3. The `!r` Format Specifier

```python
print(f"Vocabulary: {chars!r}\n")
```

The `!r` forces the value to be displayed using its **`repr()`** representation instead of the default `str()`.

The difference is most visible with strings — `!r` wraps them in quotes and shows escape characters:

```python
text = "hello\nworld"
print(f"{text}")     # hello
                     # world       (actual newline rendered)
print(f"{text!r}")   # 'hello\nworld'  (escape shown as literal text)
```

In this line, it ensures each character is printed with quotes, making it easy to see whitespace or special characters like `'\n'`, `' '`, etc. in the vocabulary.

---

## 4. Hidden Size — What Does It Mean?

```python
hidden_size = 64
```

This defines the **dimension of the hidden state vector** — how many numbers are used to represent the model's internal "memory" at each timestep.

- **Too small** (e.g. 8) — can't remember enough, underfits
- **Too large** (e.g. 1024) — more capacity but slower, risk of overfitting
- **64** — a reasonable starting point for a small character-level model

It determines the size of the weight matrices inside the RNN.

---

## 5. The Three Weight Matrices — On a Blackboard

Think of the RNN as a **box** that processes one character at a time. Inside that box, there are transformations using three weight matrices.

### What goes INTO the box?

Two things at every step:

1. The **current character** — a one-hot vector of size `vocab_size` (let's say 70)
2. The **previous hidden state** — a vector of size `hidden_size` (64)

```
Current character (size 70) ──┐
                               ├──▶ [  RNN Cell  ] ──▶ Output hidden state (size 64)
Previous hidden state (size 64)┘
```

### Matrix W1 — "How much should I care about the input?"

```
Shape: (70, 64)

         64 columns
      ┌─────────────┐
 70   │             │
rows  │    W1       │
      │             │
      └─────────────┘

It takes a character (70 numbers) and squishes it to 64 numbers
```

### Matrix W2 — "How much should I remember from past?"

```
Shape: (64, 64)

         64 columns
      ┌─────────────┐
 64   │             │
rows  │    W2       │
      │             │
      └─────────────┘

It takes previous hidden state (64 numbers) and produces 64 numbers
```

### The math:

```
new_hidden = tanh( input × W1  +  old_hidden × W2 )
                        (70,64)        (64,64)
```

```
input × W1        →  (1, 70) × (70, 64)  =  (1, 64)
old_hidden × W2   →  (1, 64) × (64, 64)  =  (1, 64)
                                      sum  =  (1, 64)  ← new hidden state!
```

### Intuition:

- `W1` — "What does this new character tell me?"
- `W2` — "What should I carry forward from what I already knew?"
- Both produce a **64-number summary**, which gets added together to form the new hidden state

That's it — `hidden_size = 64` just means "I use 64 numbers to represent my memory at each step."

---

## 6. Why Is a Character 70 Numbers?

It's not 70 numbers naturally — we **convert** it using **one-hot encoding**.

### Step 1: You have a vocabulary of 70 unique characters

```
Index 0  →  'a'
Index 1  →  'b'
Index 2  →  'c'
...
Index 69 →  'z'
```

(70 is just an example — your actual `vocab_size` depends on how many unique chars are in your text)

### Step 2: To feed 'b' to the RNN, we create a vector of 70 zeros with 1 at index 1

```
'a' → [1, 0, 0, 0, ... 0]   ← 70 numbers
'b' → [0, 1, 0, 0, ... 0]   ← 70 numbers
'c' → [0, 0, 1, 0, ... 0]   ← 70 numbers
```

That's **one-hot encoding** — one 1, rest all 0s.

### Why?

The RNN can't understand `'b'` — it's a letter. It only understands **numbers**. So we translate each character into a vector the size of our vocabulary.

```
Character 'b'
     │
     ▼
[0, 1, 0, 0, 0, ..., 0]   ← this is what goes into the RNN
 └────────────────────┘
       70 numbers
```

That's why `input × W1` is `(1, 70) × (70, 64)` — because each character enters as a 70-length vector.

---

## 7. The Full RNN Pass

So one complete pass through the RNN cell looks like:

```
input × W1  +  hidden × W2  →  new hidden  × W3  →  prediction
```

### What is W3?

`W3` is a third weight matrix that converts the 64-number hidden state back to 70 (vocab_size) numbers — one score per character. Highest score wins = predicted next character.

```
hidden state (1, 64)  ×  W3 (64, vocab_size)  =  scores (1, vocab_size)
```

---

## 8. What Do We Do With the Prediction?

We compare the prediction with the **actual next character** and calculate how wrong we were — that's the **loss**.

### Example:

Suppose the input character is `'h'` and the actual next character is `'e'`.

The model outputs scores for all 70 characters. Let's say it predicted:

```
'a' → 5
'b' → 2
'e' → 1     ← actual answer, but low score!
'z' → 8     ← model thinks 'z' is most likely
...
```

**Loss = "How bad was my guess?"**

```
predicted:  'z' (score 8)
actual:     'e' (score 1)

Loss is HIGH → model was very wrong
```

### Then what?

We use the loss to **adjust all three weight matrices** (W1, W2, W3) slightly so that next time, the score for `'e'` would be higher.

### The full training loop:

```
1. FORWARD PASS
   input × W1 + hidden × W2 → hidden × W3 → prediction

2. CALCULATE LOSS
   prediction vs actual next character → "how wrong am I?"

3. BACKWARD PASS (backpropagation)
   "Which weights caused the error, and by how much?"

4. UPDATE WEIGHTS
   W1 = W1 - small adjustment
   W2 = W2 - small adjustment
   W3 = W3 - small adjustment
```

Repeat thousands of times and the model gradually gets better at predicting the next character.

---

## 9. Vocabulary Must Stay the Same During Inference

**Yes!** The vocabulary must stay the **exact same** during inference as it was during training.

### Why?

Because W3 is shaped `(64, vocab_size)` — it produces one score per character in the vocabulary. The model learned that:

```
Index 0  →  'a'
Index 1  →  'b'
Index 27 →  'z'
...
```

If you change the vocabulary at inference time, the indices shift, and the model's learned weights become **meaningless**.

### Example of what goes wrong:

```
During training:          During inference (changed vocab):
Index 0 → 'a'            Index 0 → '!'    ← shifted!
Index 1 → 'b'            Index 1 → 'a'
Index 2 → 'c'            Index 2 → 'b'
```

Now when the model outputs index 1, it thinks it's predicting `'b'` but your vocab says it's `'a'`. Complete garbage.

### That's why in practice:

- The vocabulary is saved alongside the model (as part of the model artifact)
- At inference time, you load the **same** `char_to_idx` and `idx_to_char` mappings
- If new characters appear that weren't in training, the model can't handle them — they'd need an `<UNK>` (unknown) token or retraining

---

## Quick Reference: The Full Pipeline

```
Text
 │
 ▼
Build vocabulary (chars, char_to_idx, idx_to_char)
 │
 ▼
Convert characters to one-hot vectors (vocab_size numbers each)
 │
 ▼
Feed into RNN:
   input × W1 + hidden × W2 → tanh → new hidden × W3 → scores
 │
 ▼
Compare scores with actual next character → loss
 │
 ▼
Backpropagate loss → adjust W1, W2, W3
 │
 ▼
Repeat until the model learns to predict well
 │
 ▼
At inference: feed a seed character, let the model predict one character at a time
```
