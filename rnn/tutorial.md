# Recurrent Neural Networks (RNN) — A Complete Tutorial

This tutorial walks through every concept and every line of code in `rnn.py`. By the end, you will understand how RNNs work from first principles — no frameworks, no magic, just math and Python.

---

## Table of Contents

1. [What is an RNN and Why Does It Exist?](#1-what-is-an-rnn-and-why-does-it-exist)
2. [The Big Picture](#2-the-big-picture)
3. [Part 1 — The RNN Cell (rnn.py lines 38–92)](#3-part-1--the-rnn-cell)
4. [Part 2 — The Full RNN Loop (rnn.py lines 108–141)](#4-part-2--the-full-rnn-loop)
5. [Part 3 — Softmax and Cross-Entropy Loss (rnn.py lines 158–179)](#5-part-3--softmax-and-cross-entropy-loss)
6. [Part 4 — Backpropagation Through Time (rnn.py lines 201–268)](#6-part-4--backpropagation-through-time-bptt)
7. [Part 5 — The Training Loop (rnn.py lines 275–349)](#7-part-5--the-training-loop)
8. [Part 6 — Text Generation (rnn.py lines 363–399)](#8-part-6--text-generation)
9. [Part 7 — The Demo (rnn.py lines 406–439)](#9-part-7--the-demo)
10. [Key Concepts Summary](#10-key-concepts-summary)
11. [Limitations of Vanilla RNNs](#11-limitations-of-vanilla-rnns)

---

## 1. What is an RNN and Why Does It Exist?

### The Problem with Regular Neural Networks

A standard feedforward neural network takes a **fixed-size input** and produces a **fixed-size output**. Think of it like this: you hand it one photo, and it tells you "cat" or "dog."

But many real-world tasks involve **sequences** — data where order matters:

- **Text**: "The cat sat" is different from "sat The cat"
- **Speech**: audio frames must be processed in order
- **Machine Translation** (the original use case): translating "I love you" to French requires understanding the whole sentence, not just individual words
- **Time series**: stock prices, weather data, sensor readings

A regular neural network has no concept of "before" and "after." It sees each input as independent.

### The RNN Solution

An RNN solves this by introducing a **hidden state** — a vector that acts as the network's memory. At each time step, the RNN:

1. Reads the current input
2. Combines it with its memory of everything it has seen so far
3. Updates its memory
4. Produces an output

This creates a loop: the output of step 1 becomes part of the input for step 2. That loop is what makes it "recurrent."

### The Name

"Recurrent" = recurring/happening repeatedly. The same computation repeats at every time step, with the hidden state carrying information forward.

---

## 2. The Big Picture

Before diving into code, here is the complete flow of our RNN:

```
Training:

  Text: "hello world"
       ↓
  Split into character sequences: ["h","e","l","l","o"] → ["e","l","l","o"," "]
       ↓
  Convert each character to one-hot vector (input) and target index
       ↓
  FORWARD PASS:
    h_0 = zeros
    h_1 = tanh(W_xh @ "h"     + W_hh @ h_0 + b_h)    →  y_1 = W_hy @ h_1 + b_y
    h_2 = tanh(W_xh @ "e"     + W_hh @ h_1 + b_h)    →  y_2 = W_hy @ h_2 + b_y
    h_3 = tanh(W_xh @ "l"     + W_hh @ h_2 + b_h)    →  y_3 = W_hy @ h_3 + b_y
    ...
       ↓
  Compute Loss: how wrong are the predictions?
       ↓
  BACKWARD PASS (BPTT):
    Compute gradients for all weights, going backward through time
       ↓
  UPDATE WEIGHTS:
    W = W - learning_rate * gradient
       ↓
  Repeat for many epochs until the loss decreases
```

The learnable parameters are:
- **W_xh** — how much to weight the current input
- **W_hh** — how much to weight the past memory
- **W_hy** — how to convert memory into a prediction
- **b_h, b_y** — bias terms

Everything else (hidden states, outputs, probabilities) is computed from these five parameters.

---

## 3. Part 1 — The RNN Cell

**Code location**: `rnn.py` lines 38–92

The RNN cell is the heart of the entire system. It processes **one single time step**.

### 3.1 Initialization — Creating the Weights

```python
class RNNCell:
    def __init__(self, input_size, hidden_size, output_size):
```

Three numbers define the cell:

| Parameter | Meaning | Example |
|-----------|---------|---------|
| `input_size` | Size of each input vector | 23 (one-hot for 23 unique characters) |
| `hidden_size` | Size of the memory vector | 64 (we chose this) |
| `output_size` | Size of the output vector | 23 (predict among 23 characters) |

#### Weight Matrices

```python
self.W_xh = np.random.randn(hidden_size, input_size) * scale_xh
self.W_hh = np.random.randn(hidden_size, hidden_size) * scale_hh
self.W_hy = np.random.randn(output_size, hidden_size) * scale_hy
```

Let's understand each one:

**W_xh (input → hidden)** — shape: `(hidden_size, input_size)`, e.g., `(64, 23)`

This matrix transforms the input character into the hidden dimension. When we do `W_xh @ x_t`, we're projecting a 23-dimensional one-hot vector into a 64-dimensional space. This is like saying "given this character, here's a 64-number summary."

**W_hh (hidden → hidden)** — shape: `(hidden_size, hidden_size)`, e.g., `(64, 64)`

This is the **recurrent** weight matrix — the most important one. It transforms the previous hidden state into the current space. When we do `W_hh @ h_prev`, we're saying "given what I remember from before, here's how to update that memory." This is what makes the RNN "recurrent."

**W_hy (hidden → output)** — shape: `(output_size, hidden_size)`, e.g., `(23, 64)`

This projects the hidden state back to the output space. It converts the 64-dimensional memory into a 23-dimensional prediction (one score per character).

#### Why the scaling?

```python
scale_xh = np.sqrt(1.0 / input_size)
self.W_xh = np.random.randn(hidden_size, input_size) * scale_xh
```

`np.random.randn` produces random numbers from a normal distribution with mean 0 and standard deviation 1. If we used these directly, the matrix multiplication could produce very large or very small values, causing the tanh activation to saturate (always outputting -1 or 1, killing gradients).

By scaling by `1/sqrt(n)` where n is the input dimension, we keep the variance of the output roughly constant. This is called **Xavier initialization**. It helps the network learn faster and more stably.

#### Bias Vectors

```python
self.b_h = np.zeros((hidden_size, 1))   # bias for hidden state
self.b_y = np.zeros((output_size, 1))   # bias for output
```

Biases are initialized to zero (standard practice). They allow the network to shift the activation function, giving it more flexibility. Think of them as the "y-intercept" in `y = mx + b`.

### 3.2 The Forward Pass — Processing One Time Step

```python
def forward(self, x_t, h_prev):
```

This is where the actual computation happens. Let's break it down line by line.

#### Step 1: Combine input and previous memory

```python
z = self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h
```

This is the core RNN equation. Let's trace through a concrete example:

- `x_t` is a one-hot vector for the character "h", shape `(23, 1)`, e.g., `[1, 0, 0, ..., 0]`
- `h_prev` is the hidden state from the last step, shape `(64, 1)`, initially all zeros
- `W_xh @ x_t` — shape `(64, 23) @ (23, 1) = (64, 1)` — extracts the column of W_xh corresponding to "h"
- `W_hh @ h_prev` — shape `(64, 64) @ (64, 1) = (64, 1)` — transforms the previous memory
- Adding them together: the new "raw memory" is influenced by both the current input AND the past

The `@` operator is matrix multiplication in Python. It's how we compute dot products between matrices and vectors.

#### Step 2: Apply the activation function

```python
h_next = np.tanh(z)
```

**tanh** (hyperbolic tangent) squashes any value into the range [-1, 1]:

```
tanh(-∞) = -1
tanh(0)  =  0
tanh(+∞) =  1
```

Why tanh and not something else?
- It's symmetric around zero (unlike sigmoid which outputs [0, 1])
- It has strong gradients near zero (good for learning)
- It bounds the hidden state, preventing it from growing unbounded

Without this nonlinearity, the whole RNN would collapse into a single linear transformation (because composing linear operations gives another linear operation). The nonlinearity is what gives the RNN its expressive power.

#### Step 3: Produce the output

```python
y_t = self.W_hy @ h_next + self.b_y
```

This projects the hidden state into the output space. For our character-level model, `y_t` is a vector of 23 raw scores (one per character). Higher score = the network thinks that character is more likely to come next.

These raw scores are called **logits**. They aren't probabilities yet — that conversion happens later with softmax.

#### Step 4: Cache for backpropagation

```python
cache = (x_t, h_prev, h_next)
return h_next, y_t, cache
```

We save `x_t`, `h_prev`, and `h_next` because we'll need them during backpropagation to compute gradients. This is a common pattern in neural network implementations.

### 3.3 Visual Summary of the RNN Cell

```
         h_{t-1} (previous memory)
              │
              ▼
         ┌─────────┐
         │  W_hh   │
         └────┬────┘
              │
              ▼
  x_t ──► ┌──────┐    ┌──────┐        ┌──────┐
  (input)  │ W_xh │    │  +   │──►tanh │ h_t  │──► h_t (new memory)
           └──┬───┘    └──┬───┘       └──┬───┘
              │           │              │
              └─────►─────┘         ┌────┴────┐
                   + b_h            │  W_hy   │
                                   └────┬────┘
                                        │
                                        ▼
                                   ┌────────┐
                                   │  y_t   │──► y_t (output/prediction)
                                   └────────┘     + b_y
```

---

## 4. Part 2 — The Full RNN Loop

**Code location**: `rnn.py` lines 108–141

### 4.1 The RNN Class

```python
class RNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.cell = RNNCell(input_size, hidden_size, output_size)
        self.hidden_size = hidden_size
```

The `RNN` class wraps an `RNNCell`. The cell handles one time step; the RNN handles the full sequence by looping over the cell.

### 4.2 The Forward Pass Over a Full Sequence

```python
def forward(self, inputs):
    h = np.zeros((self.hidden_size, 1))   # h_0 = zeros (no memory yet)

    outputs = []
    hidden_states = [h]    # save h_0
    caches = []

    for x_t in inputs:
        h, y_t, cache = self.cell.forward(x_t, h)
        outputs.append(y_t)
        hidden_states.append(h)
        caches.append(cache)

    return outputs, hidden_states, caches
```

This is beautifully simple. Let's trace through with input "hello":

```
Time step 0: x_0 = "h", h_{-1} = [0,0,...,0]
             h_0 = tanh(W_xh @ "h" + W_hh @ [0,...,0] + b_h)
             y_0 = W_hy @ h_0 + b_y

Time step 1: x_1 = "e", h_0 = [some values]
             h_1 = tanh(W_xh @ "e" + W_hh @ h_0 + b_h)
             y_1 = W_hy @ h_1 + b_y

Time step 2: x_2 = "l", h_1 = [some values]
             h_2 = tanh(W_xh @ "l" + W_hh @ h_1 + b_h)
             y_2 = W_hy @ h_2 + b_y

Time step 3: x_3 = "l", h_2 = [some values]
             h_3 = tanh(W_xh @ "l" + W_hh @ h_2 + b_h)
             y_3 = W_hy @ h_3 + b_y

Time step 4: x_4 = "o", h_3 = [some values]
             h_4 = tanh(W_xh @ "o" + W_hh @ h_3 + b_h)
             y_4 = W_hy @ h_4 + b_y
```

Notice that even though `x_2` and `x_3` are both "l", the outputs `y_2` and `y_3` will be different because the hidden states `h_1` and `h_2` are different. The hidden state captures **context**.

### 4.3 Why h_0 = Zeros?

At the very beginning, there is no "previous memory." We use zeros as a neutral starting point. The network learns to work with this convention.

In some applications, people make `h_0` learnable (a parameter the network can optimize), but for most tasks, zeros work fine.

### 4.4 The "Unrolled" View

It's common to visualize an RNN by "unrolling" it across time:

```
  x_0     x_1     x_2     x_3     x_4
   │       │       │       │       │
   ▼       ▼       ▼       ▼       ▼
 ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐
 │Cell│──►│Cell│──►│Cell│──►│Cell│──►│Cell│
 └─┬─┘   └─┬─┘   └─┬─┘   └─┬─┘   └─┬─┘
   │       │       │       │       │
   ▼       ▼       ▼       ▼       ▼
  y_0     y_1     y_2     y_3     y_4
```

**Important**: All cells share the SAME weights (W_xh, W_hh, W_hy). There are not five different sets of weights. The same function is applied five times with different inputs and hidden states. This is called **weight sharing** and is a key property of RNNs.

---

## 5. Part 3 — Softmax and Cross-Entropy Loss

**Code location**: `rnn.py` lines 158–179

### 5.1 Softmax — Converting Scores to Probabilities

```python
def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / np.sum(exp_logits)
```

The RNN outputs raw scores called **logits**. Logits can be any real number: -50, 0, 3.7, 100. To turn them into a probability distribution (values between 0 and 1 that sum to 1), we use softmax:

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) for all j)
```

**Example**: Say our logits for three characters are `[2.0, 1.0, 0.1]`

```
exp(2.0) = 7.389
exp(1.0) = 2.718
exp(0.1) = 1.105

sum = 7.389 + 2.718 + 1.105 = 11.212

P(char_0) = 7.389 / 11.212 = 0.659  (65.9%)
P(char_1) = 2.718 / 11.212 = 0.242  (24.2%)
P(char_2) = 1.105 / 11.212 = 0.099  ( 9.9%)
```

The highest logit gets the highest probability. Softmax exaggerates differences — a small advantage in logits becomes a large advantage in probability.

#### Why subtract the max?

```python
exp_logits = np.exp(logits - np.max(logits))
```

This is a **numerical stability trick**. If logits are large (say 1000), `exp(1000)` overflows to infinity. Subtracting the max ensures the largest value passed to `exp` is 0, so no overflow can happen. The math is still correct because:

```
exp(z_i - max) / sum(exp(z_j - max)) = exp(z_i) / sum(exp(z_j))
```

The `max` cancels out in the numerator and denominator.

### 5.2 Cross-Entropy Loss — Measuring Prediction Quality

```python
def cross_entropy_loss(logits, target_index):
    probs = softmax(logits)
    prob = np.clip(probs[target_index, 0], 1e-12, 1.0)
    return -np.log(prob)
```

Cross-entropy loss answers: "How surprised was the model by the correct answer?"

**If the model predicted the correct character with 90% probability:**
```
loss = -log(0.90) = 0.105  (low loss = good prediction)
```

**If the model predicted the correct character with 1% probability:**
```
loss = -log(0.01) = 4.605  (high loss = bad prediction)
```

**If the model predicted the correct character with 99.99% probability:**
```
loss = -log(0.9999) = 0.0001  (near-zero loss = nearly perfect)
```

The loss is always positive. It approaches 0 for perfect predictions and approaches infinity for terrible ones. The `np.clip` prevents `log(0)` which would be undefined.

### 5.3 Why Cross-Entropy?

Cross-entropy comes from information theory. It measures the number of bits needed to encode the true distribution using the predicted distribution. In practice, it's the standard loss function for classification problems because:

1. It produces large gradients when the model is wrong and confident
2. It produces small gradients when the model is right (avoids overshooting)
3. Combined with softmax, it simplifies beautifully during backprop (as we'll see)

---

## 6. Part 4 — Backpropagation Through Time (BPTT)

**Code location**: `rnn.py` lines 201–268

This is the most mathematically involved section. Take it slowly.

### 6.1 What is BPTT?

In a regular neural network, backpropagation computes how much each weight contributed to the error, so we can adjust it. In an RNN, the same weights are used at every time step. So we need to figure out how each weight contributed to the error at **every** time step, and add up all those contributions.

This is called **Backpropagation Through Time** because we're propagating gradients backward through the sequence — through "time."

### 6.2 The Chain Rule Refresher

The chain rule says: if `z = f(g(x))`, then `dz/dx = dz/dg * dg/dx`.

In neural networks, everything is a chain of operations. To find how the loss changes with respect to an early weight, we multiply (chain) gradients backward through all the operations.

### 6.3 Step-by-Step Derivation

Let's trace the gradient flow for one time step `t`.

The forward computation was:
```
z_t   = W_xh @ x_t + W_hh @ h_{t-1} + b_h       (raw hidden state)
h_t   = tanh(z_t)                                   (activated hidden state)
y_t   = W_hy @ h_t + b_y                            (output logits)
L_t   = cross_entropy(softmax(y_t), target_t)       (loss at time t)
```

Now, going backward:

#### Gradient of loss w.r.t. logits (output gradient)

```python
dy = probs.copy()
dy[target, 0] -= 1.0
```

This is the combined gradient of softmax + cross-entropy. The result is beautifully simple: the gradient is the predicted probability distribution, minus 1 from the correct class.

**Example**: If predictions are `[0.7, 0.2, 0.1]` and the correct class is index 1:
```
gradient = [0.7, 0.2 - 1.0, 0.1] = [0.7, -0.8, 0.1]
```

The correct class gets a negative gradient ("increase this score!") while incorrect classes get positive gradients ("decrease these scores").

#### Gradient of loss w.r.t. output weights

```python
grads['W_hy'] += dy @ h_next.T
grads['b_y']  += dy
```

By the chain rule: `dL/dW_hy = dL/dy * dy/dW_hy = dL/dy * h_t^T`

The `+=` is because we accumulate gradients from ALL time steps. The same `W_hy` is used at every step, so each step contributes to its gradient.

#### Gradient of loss w.r.t. hidden state

```python
dh = cell.W_hy.T @ dy + dh_next
```

The hidden state receives gradients from two sources:
1. **From the output at this time step**: `W_hy^T @ dy` — "how should h change to reduce the output error?"
2. **From future time steps**: `dh_next` — "how should h change to reduce errors at later time steps?"

This second term is what makes BPTT special. The gradient flows backward through the recurrent connection.

#### Gradient through tanh

```python
dh_raw = dh * (1 - h_next ** 2)
```

The derivative of `tanh(z)` is `1 - tanh(z)^2`. Since `h_next = tanh(z)`, we get `1 - h_next^2`.

This is a Hadamard (element-wise) product, not a matrix multiply. Each element of the gradient is scaled by how much the tanh was saturated at that position. When `h_next` is close to ±1, the gradient is near zero (the "vanishing gradient" problem — more on this later).

#### Gradients for input and recurrent weights

```python
grads['W_xh'] += dh_raw @ x_t.T
grads['W_hh'] += dh_raw @ h_prev.T
grads['b_h']  += dh_raw
```

By the chain rule:
- `dL/dW_xh = dL/dh_raw * dh_raw/dW_xh = dh_raw @ x_t^T`
- `dL/dW_hh = dL/dh_raw * dh_raw/dW_hh = dh_raw @ h_{t-1}^T`
- `dL/db_h = dL/dh_raw * dh_raw/db_h = dh_raw` (sum over batch)

Again, we use `+=` because these weights are shared across all time steps.

#### Passing the gradient to the previous time step

```python
dh_next = cell.W_hh.T @ dh_raw
```

This is the crucial line. It computes how the loss at time `t` depends on the hidden state at time `t-1`. This gradient will be added to `dh` in the next iteration of the backward loop (which processes time step `t-1`).

The equation `dh_{t-1} = W_hh^T @ dh_raw_t` comes from differentiating `z_t = ... + W_hh @ h_{t-1} + ...` with respect to `h_{t-1}`.

### 6.4 Gradient Clipping

```python
for key in grads:
    np.clip(grads[key], -clip_value, clip_value, out=grads[key])
```

RNNs have a well-known **exploding gradient** problem. Because the gradient at each time step involves multiplication by `W_hh^T`, and these multiplications compound over many time steps, gradients can grow exponentially.

If a sequence has 100 time steps, the gradient involves roughly `W_hh^100`, which can be astronomically large. Gradient clipping caps the magnitude at `clip_value` (here, 5.0), preventing this explosion.

### 6.5 Visual Summary of BPTT

```
Forward:
  h_0 ──► h_1 ──► h_2 ──► h_3 ──► ...
          │       │       │
          y_1     y_2     y_3
          L_1     L_2     L_3

Backward (gradient flow):
  ... ──◄ h_3 ──◄ h_2 ──◄ h_1 ──◄ h_0
          ▲       ▲       ▲
          │       │       │
         dL_3    dL_2    dL_1
       (from     (from    (from
        output   output   output
        AND      AND      AND
        h_4)     h_3)     h_2)
```

At each time step, the gradient flowing backward has two sources:
- The loss at the current step (vertical arrow)
- The gradient from the next step (horizontal arrow)

---

## 7. Part 5 — The Training Loop

**Code location**: `rnn.py` lines 275–349

### 7.1 Overview

The training loop ties everything together. For each epoch (full pass over the data):

1. Split the text into overlapping sequences
2. For each sequence: forward pass → compute loss → BPTT → update weights
3. Print progress periodically

### 7.2 Preparing the Data

```python
input_chars  = data[i:i + seq_length]
target_chars = data[i + 1:i + seq_length + 1]
```

This is the key data preparation trick. For the text "hello world" with `seq_length=5`:

```
Input:  "hello"     → [h, e, l, l, o]
Target: "ello "     → [e, l, l, o, ' ']
```

The target is the input shifted by one character. This creates the training signal: "given 'h', predict 'e'"; "given 'he', predict 'l'"; and so on.

### 7.3 One-Hot Encoding

```python
x = np.zeros((vocab_size, 1))
x[char_to_idx[ch_in]] = 1.0
```

Characters can't be directly fed into a neural network — they need to be converted to numbers. **One-hot encoding** represents each character as a vector of zeros with a single 1 at the character's index.

For a vocabulary of `[' ', '!', '.', 'a', 'b', ...]`:
- ' ' → `[1, 0, 0, 0, 0, ...]`
- '!' → `[0, 1, 0, 0, 0, ...]`
- 'a' → `[0, 0, 0, 1, 0, ...]`

Each vector has length equal to the vocabulary size (23 in our demo).

### 7.4 Weight Update (SGD)

```python
for param_name in ['W_xh', 'W_hh', 'W_hy', 'b_h', 'b_y']:
    param = getattr(cell, param_name)
    param -= learning_rate * grads[param_name]
```

This is **Stochastic Gradient Descent (SGD)**. For each weight:

```
weight = weight - learning_rate * gradient
```

The gradient tells us the direction of steepest increase in loss. By subtracting it (scaled by the learning rate), we move the weight in the direction of steepest **decrease** in loss.

The **learning rate** controls how big of a step we take:
- Too large: overshoot the minimum, loss oscillates
- Too small: take forever to converge
- Just right: steady decrease in loss

In our code, we use 0.1, which is a reasonable starting point for a small RNN.

### 7.5 Hidden State Continuity

```python
# At the end of each batch:
h_prev = hidden_states[-1]
```

Instead of resetting the hidden state to zero between batches, we carry it forward. This gives the RNN continuous context across batch boundaries. It's like reading a book: when you finish one paragraph, you don't forget everything — you carry your understanding into the next.

However, at the start of each epoch, we do reset to zeros:
```python
h_prev = np.zeros((rnn.hidden_size, 1))
```

### 7.6 Smoothed Loss

```python
smooth_loss = 0.999 * smooth_loss + 0.001 * avg_loss
```

This is an **exponential moving average** of the loss. Raw loss fluctuates a lot between batches, making it hard to see the trend. Smoothing it makes the progress visible. The 0.999/0.001 coefficients mean the current loss contributes only 0.1% to the displayed value, with 99.9% coming from history.

---

## 8. Part 6 — Text Generation

**Code location**: `rnn.py` lines 363–399

### 8.1 The Generation Process

After training, we can use the RNN to generate new text. The process:

1. **Prime**: Feed the seed text through the network to build up a relevant hidden state
2. **Predict**: Use the hidden state to produce a probability distribution over characters
3. **Sample**: Pick a character from that distribution (not just the most likely one!)
4. **Feed back**: Use the sampled character as the next input
5. **Repeat**: Steps 2-4 for as many characters as desired

### 8.2 Priming the Network

```python
for ch in seed_text:
    x = np.zeros((vocab_size, 1))
    x[char_to_idx[ch]] = 1.0
    h, _, _ = rnn.cell.forward(x, h)
```

We feed each character of the seed text ("h" in our demo) through the network. We don't care about the outputs here — we just want to build up the hidden state to the right context.

### 8.3 Temperature — Controlling Randomness

```python
probs = softmax(logits / temperature)
```

The `temperature` parameter controls how random the output is:

- **Low temperature (0.2)**: The distribution becomes "sharper" — the most likely character is chosen almost always. Output is repetitive but consistent.
- **High temperature (0.8)**: The distribution stays "flatter" — less likely characters get picked more often. Output is more varied but may be less coherent.
- **Temperature = 1.0**: Use the raw distribution without modification.

Mathematically, dividing logits by a small number (0.2) makes all logits 5x larger. Since softmax is exponential, this exaggerates differences. Dividing by a larger number (0.8) only makes logits 1.25x larger, preserving more of the original uncertainty.

### 8.4 Sampling vs. Argmax

```python
idx = np.random.choice(vocab_size, p=probs.flatten())
```

We sample from the probability distribution rather than always picking the most likely character (`argmax`). This is important because:

- `argmax` would produce the same output every time (deterministic)
- Sampling adds variety, which makes the output more interesting
- It occasionally picks unlikely characters, which can lead to creative combinations

---

## 9. Part 7 — The Demo

**Code location**: `rnn.py` lines 406–439

### 9.1 The Training Text

```python
text = "hello world! this is a simple rnn learning to predict text. "
text += "recurrent neural networks process sequences one step at a time. "
```

We use a tiny training text (124 characters, 23 unique characters). This is intentionally small so the demo runs quickly. A real character-level language model would train on megabytes of text.

### 9.2 Building the Vocabulary

```python
chars = sorted(set(text))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for ch, i in char_to_idx.items()}
vocab_size = len(chars)
```

- `set(text)` gets all unique characters
- `sorted()` puts them in a consistent order
- `char_to_idx` maps each character to a unique integer (for one-hot encoding)
- `idx_to_char` is the reverse map (for converting predictions back to characters)

### 9.3 Network Configuration

```python
hidden_size = 64
rnn = RNN(input_size=vocab_size, hidden_size=hidden_size, output_size=vocab_size)
```

- `input_size = vocab_size = 23`: one dimension per character (one-hot encoding)
- `hidden_size = 64`: the size of the memory vector — a hyperparameter we chose
- `output_size = vocab_size = 23`: one score per character (predicting the next character)

Total parameters:
```
W_xh:  64 × 23  = 1,472
W_hh:  64 × 64  = 4,096
W_hy:  23 × 64  = 1,472
b_h:   64       = 64
b_y:   23       = 23
                     ─────
Total:              7,127 parameters
```

That's tiny by modern standards (GPT-3 has 175 billion), but enough to learn patterns in our small text.

### 9.4 Training Parameters

```python
train(rnn, text, char_to_idx, idx_to_char,
      seq_length=20, learning_rate=0.1,
      num_epochs=200, print_every=25)
```

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `seq_length` | 20 | Process 20 characters at a time |
| `learning_rate` | 0.1 | Step size for weight updates |
| `num_epochs` | 200 | Number of full passes over the data |
| `print_every` | 25 | Print progress every 25 epochs |

### 9.5 What to Expect from the Output

At the beginning, the output is random gibberish. As training progresses, you'll see:
- Common character pairs emerging ("he", "ll", "o ")
- Repeated patterns from the training text
- Eventually, fragments of recognizable words

With only 124 characters of training data, the model can't learn much. But with more data, the same architecture can produce surprisingly coherent text.

---

## 10. Key Concepts Summary

### The RNN Equation
```
h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
```
This is the single equation that defines an RNN. Everything else builds on it.

### Key Ideas

| Concept | What It Means |
|---------|--------------|
| **Hidden State** | The RNN's memory — a compressed summary of all past inputs |
| **Weight Sharing** | The same weights are reused at every time step |
| **BPTT** | Backpropagation applied across time steps — gradients accumulate backward |
| **One-Hot Encoding** | Representing discrete tokens as sparse vectors with a single 1 |
| **Softmax** | Converting raw scores to a probability distribution |
| **Cross-Entropy** | Measuring how "surprised" the model is by the correct answer |
| **Gradient Clipping** | Preventing exploding gradients by capping their magnitude |
| **Temperature** | Controlling the randomness of generated text |

### The Five Learnable Parameters

| Parameter | Shape | Role |
|-----------|-------|------|
| `W_xh` | `(hidden, input)` | How much to pay attention to current input |
| `W_hh` | `(hidden, hidden)` | How much to pay attention to past memory |
| `b_h` | `(hidden, 1)` | Bias for hidden state |
| `W_hy` | `(output, hidden)` | How to convert memory to prediction |
| `b_y` | `(output, 1)` | Bias for output |

These are the only things the network learns. Everything else is computed.

---

## 11. Limitations of Vanilla RNNs

This implementation is a "vanilla" RNN — the simplest form. In practice, vanilla RNNs have serious limitations that led to the development of more advanced architectures:

### Vanishing Gradients

The gradient at time step `t` with respect to time step `t-k` involves multiplying by `W_hh^k`. If the largest eigenvalue of `W_hh` is less than 1, this product shrinks exponentially. After 20-30 time steps, the gradient is essentially zero.

**Consequence**: The RNN can't learn long-range dependencies. It "forgets" what happened many steps ago.

**Solutions**: LSTM (Long Short-Term Memory) and GRU (Gated Recurrent Unit) introduce gating mechanisms that allow gradients to flow unchanged across many time steps.

### Exploding Gradients

Conversely, if the largest eigenvalue is greater than 1, the gradient grows exponentially. This is why we need gradient clipping.

### Sequential Processing

RNNs must process sequences one step at a time — you can't compute `h_t` until you've computed `h_{t-1}`. This makes training slow because it can't be parallelized across time steps.

**The Transformer's solution**: Process all positions simultaneously using attention, which is why Transformers replaced RNNs for most NLP tasks.

### Why Learn RNNs Then?

- They're the foundation of sequence modeling — LSTMs and GRUs are just RNNs with extra mechanisms
- The concepts (hidden state, BPTT, sequence processing) carry over to all sequence models
- Understanding RNNs makes Transformers easier to understand (Transformers were designed to solve RNN problems)
- They're still used in edge computing, real-time systems, and small-device scenarios

---

## Next Steps

After understanding this code, you might want to explore:

1. **LSTM** — Add forget/input/output gates to the RNN cell to solve the vanishing gradient problem
2. **GRU** — A simpler alternative to LSTM with fewer parameters
3. **Bidirectional RNN** — Process sequences forward AND backward for better context
4. **Attention Mechanism** — Let the network focus on specific parts of the input sequence (the bridge to Transformers)
5. **Seq2Seq** — Use two RNNs (encoder + decoder) for machine translation

Each of these builds directly on the concepts covered in this tutorial.
