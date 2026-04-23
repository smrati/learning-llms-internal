# Encoder-Decoder Architecture for Machine Translation

A beginner-friendly walkthrough of how the encoder-decoder architecture works for translating one language to another.

---

## The Problem

Translate "I love you" (English) → "Je t'aime" (French).

The model needs to:
1. **Read** the entire source sentence
2. **Understand** its meaning
3. **Generate** the translation one word at a time

---

## The Encoder — "Read and Understand"

The encoder is an RNN that reads the source sentence one word at a time.

```
"I"     "love"     "you"     <END>
  │        │         │
  ▼        ▼         ▼
┌────┐  ┌────┐   ┌────┐
│RNN │─▶│RNN │──▶│RNN │──▶  h₃ = fixed-length vector
└────┘  └────┘   └────┘
```

At each step:
```
h₁ = RNN("I", h₀)
h₂ = RNN("love", h₁)
h₃ = RNN("you", h₂)
```

After reading all words, the final hidden state `h₃` is the **fixed-length representation** — a compressed summary of the entire source sentence.

Think of it as the encoder reading the sentence and saying: *"OK, I've understood what this means, here's my summary in 64 numbers."*

---

## The Bottleneck

```
Encoder (English RNN)          Decoder (French RNN)

┌─────────────────┐           ┌─────────────────┐
│ "I love you"    │           │ "Je t'aime"     │
│                  │           │                  │
│  h₁ → h₂ → h₃ ─┼── 64 ────┼─▶ s₁ → s₂ → s₃ │
│                  │   numbers │                  │
└─────────────────┘           └─────────────────┘
                              ▲
                     h₃ is passed as
                     initial hidden state
                     to the decoder
```

The entire meaning of "I love you" is squeezed into `h₃` — that's the **bottleneck**. The decoder only gets this one vector to work with.

---

## The Decoder — "Generate One Word at a Time"

The decoder is another RNN that generates the target sentence **autoregressively** — meaning each prediction becomes the input for the next step.

### Step 1: Start

```
Input: <START> token + h₃ (from encoder)
Output: "Je"

  <START> ──▶ [RNN] ──▶ prediction ──▶ "Je"
                ▲
                │
               h₃ (encoder's summary)
```

### Step 2: Use previous prediction as input

```
Input: "Je" + previous hidden state
Output: "t'aime"

  "Je" ──▶ [RNN] ──▶ prediction ──▶ "t'aime"
              ▲
              │
         decoder's
         hidden state
         from step 1
```

### Step 3: Continue

```
Input: "t'aime"
Output: <END>

  "t'aime" ──▶ [RNN] ──▶ prediction ──▶ <END>
                  ▲
                  │
             decoder's
             hidden state
             from step 2
```

When the decoder predicts `<END>`, it stops.

---

## Full Picture

```
ENCODER SIDE                          DECODER SIDE

"I"    "love"    "you"    <END>      <START>    "Je"    "t'aime"   <END>
 │       │         │                  │         │         │
 ▼       ▼         ▼                  ▼         ▼         ▼
┌───┐  ┌───┐    ┌───┐              ┌───┐    ┌───┐    ┌───┐
│RNN│─▶│RNN│───▶│RNN│─────────────▶│RNN│───▶│RNN│───▶│RNN│
└───┘  └───┘    └───┘     h₃       └───┘    └───┘    └───┘
                            │                    │
                            │        ┌───────────┤
                            │        │           │
                            ▼        ▼           ▼
                         initial   predict    predict
                         hidden    "Je"      "t'aime"
                         state     from       from
                         for       <START>    "Je"
                         decoder
```

---

## Training vs Inference

### During Training — Teacher Forcing

We feed the **actual** correct French words to the decoder (not its own predictions).

```
Decoder input:  <START>  "Je"     "t'aime"
Target:         "Je"     "t'aime"  <END>
```

This is called **teacher forcing** — the model always learns from correct inputs during training, which makes learning faster and more stable.

### During Inference — Autoregressive

The decoder feeds its **own predictions** back as input.

```
Step 1: predict "Je"     → feed "Je" to next step
Step 2: predict "t'aime" → feed "t'aime" to next step
Step 3: predict <END>    → stop
```

---

## The Big Problem — The Bottleneck

The entire source sentence meaning must fit into one fixed-length vector `h₃`.

- **Short sentences** like "I love you" — works fine
- **Long sentences** like a 50-word paragraph — the encoder can't compress all that meaning into 64 numbers. Information gets lost.

This is exactly the problem that **attention** was invented to solve — letting the decoder look back at **all** encoder hidden states, not just the last one.
