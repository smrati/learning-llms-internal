"""
RNN from Scratch — A guided walkthrough
========================================
Goal: Understand how a Recurrent Neural Network works internally,
with no deep-learning framework magic.

We build:
  1. RNNCell  — the core unit that processes ONE time step
  2. RNN      — the loop that processes a full sequence
  3. Training — backprop-through-time (BPTT) with gradient clipping
  4. Demo     — character-level language model that learns to predict text

All math uses only NumPy. Every formula is annotated.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. THE RNN CELL — processes a single time step
# ---------------------------------------------------------------------------
#
# At each time step t, the RNN receives:
#   x_t  — the current input vector
#   h_{t-1} — the hidden state from the PREVIOUS time step
#
# It computes:
#   h_t = tanh( W_xh @ x_t  +  W_hh @ h_{t-1}  +  b_h )
#
# Think of h_t as the RNN's "memory" — it carries information from all
# previous time steps, compressed into a fixed-size vector.
#
# Then we produce an output:
#   y_t = W_hy @ h_t  +  b_y
#
# The output can be anything: a prediction, a classification, etc.

class RNNCell:
    """A single RNN cell that handles one time step."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # ----- Weight matrices -----
        # W_xh: transforms the input vector  (input_size  -> hidden_size)
        # W_hh: transforms the previous hidden state (hidden_size -> hidden_size)
        # W_hy: transforms the hidden state to output (hidden_size -> output_size)
        #
        # We scale initial weights by 1/sqrt(n) to keep activations in a
        # reasonable range (Xavier-like initialization).
        scale_xh = np.sqrt(1.0 / input_size)
        scale_hh = np.sqrt(1.0 / hidden_size)
        scale_hy = np.sqrt(1.0 / hidden_size)

        self.W_xh = np.random.randn(hidden_size, input_size) * scale_xh
        self.W_hh = np.random.randn(hidden_size, hidden_size) * scale_hh
        self.W_hy = np.random.randn(output_size, hidden_size) * scale_hy

        # ----- Bias vectors -----
        self.b_h = np.zeros((hidden_size, 1))   # bias for hidden state
        self.b_y = np.zeros((output_size, 1))   # bias for output

    def forward(self, x_t: np.ndarray, h_prev: np.ndarray):
        """
        Forward pass for ONE time step.

        Args:
            x_t:    input at this time step, shape (input_size, 1)
            h_prev: hidden state from previous step, shape (hidden_size, 1)

        Returns:
            h_next: new hidden state, shape (hidden_size, 1)
            y_t:    output at this step, shape (output_size, 1)
            cache:  tuple of (x_t, h_prev, h_next) saved for backprop
        """
        # --- The core RNN equation ---
        # Raw hidden state (before activation):
        #   z = W_xh @ x_t + W_hh @ h_prev + b_h
        z = self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h

        # Apply tanh activation (squashes values to [-1, 1])
        # This is what makes it nonlinear and able to learn complex patterns
        h_next = np.tanh(z)

        # Output projection
        y_t = self.W_hy @ h_next + self.b_y

        # Save everything we need for backpropagation
        cache = (x_t, h_prev, h_next)
        return h_next, y_t, cache


# ---------------------------------------------------------------------------
# 2. THE FULL RNN — processes an entire sequence step by step
# ---------------------------------------------------------------------------
#
# The RNN is really just a loop:
#
#   h_0 = zeros              (initial hidden state)
#   for t = 1, 2, ..., T:
#       h_t, y_t = RNNCell.forward(x_t, h_{t-1})
#
# That's it! The "recurrent" part is that h_t feeds back as input
# to the next time step. This is how the network "remembers" past inputs.

class RNN:
    """Full RNN that processes sequences of arbitrary length."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.cell = RNNCell(input_size, hidden_size, output_size)
        self.hidden_size = hidden_size

    def forward(self, inputs: list[np.ndarray]):
        """
        Process a full input sequence.

        Args:
            inputs: list of input vectors, each shape (input_size, 1)

        Returns:
            outputs: list of output vectors, one per time step
            hidden_states: list of hidden states [h_0, h_1, ..., h_T]
            caches: list of caches for backpropagation
        """
        # Start with zero hidden state — the RNN starts with "no memory"
        h = np.zeros((self.hidden_size, 1))

        outputs = []
        hidden_states = [h]   # include initial h_0
        caches = []

        # THE CORE LOOP: process each time step sequentially
        for x_t in inputs:
            h, y_t, cache = self.cell.forward(x_t, h)
            outputs.append(y_t)
            hidden_states.append(h)
            caches.append(cache)

        return outputs, hidden_states, caches


# ---------------------------------------------------------------------------
# 3. LOSS AND SOFTMAX — turning outputs into probabilities
# ---------------------------------------------------------------------------
#
# For a language model, we want to predict the next character.
# We convert raw outputs (logits) to probabilities using softmax:
#
#   P(class_i) = exp(logit_i) / sum(exp(logits))
#
# Then we compute cross-entropy loss:
#   L = -log(P(correct_class))
#
# This measures how "surprised" the model is by the correct answer.

def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert raw scores to probabilities that sum to 1."""
    # Subtract max for numerical stability (prevents overflow in exp)
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / np.sum(exp_logits)


def cross_entropy_loss(logits: np.ndarray, target_index: int) -> float:
    """
    Compute cross-entropy loss for a single prediction.

    Args:
        logits: raw output scores, shape (num_classes, 1)
        target_index: index of the correct class

    Returns:
        scalar loss value
    """
    probs = softmax(logits)
    # Clip to avoid log(0)
    prob = np.clip(probs[target_index, 0], 1e-12, 1.0)
    return -np.log(prob)


# ---------------------------------------------------------------------------
# 4. BACKPROPAGATION THROUGH TIME (BPTT)
# ---------------------------------------------------------------------------
#
# This is where the RNN learns. We compute gradients of the loss
# with respect to ALL weights, then update them.
#
# The key insight: since h_t depends on h_{t-1}, the gradient flows
# backward through TIME. At each step we accumulate gradients from
# all future time steps.
#
# For each time step t (going backward):
#   dL/dW_hy += dL/dy_t * dh_t           (output weight gradient)
#   dL/dW_xh += dL/dh_t * x_t            (input weight gradient)
#   dL/dW_hh += dL/dh_t * h_{t-1}        (recurrent weight gradient)
#   dL/dh_{t-1} = W_hh^T @ dL/dh_t       (gradient passed to previous step)
#
# The last line is crucial — it's how gradients flow backward through time.

def bptt(cell: RNNCell, caches: list, hidden_states: list,
         targets: list[int], clip_value: float = 5.0):
    """
    Backpropagation Through Time.

    Args:
        cell: the RNN cell with weights
        caches: list of (x_t, h_prev, h_next) from forward pass
        hidden_states: list of hidden states [h_0, h_1, ..., h_T]
        targets: list of target character indices
        clip_value: max gradient magnitude (prevents exploding gradients)

    Returns:
        grads: dict of gradients for each weight and bias
    """
    # Initialize all gradients to zero
    grads = {
        'W_xh': np.zeros_like(cell.W_xh),
        'W_hh': np.zeros_like(cell.W_hh),
        'W_hy': np.zeros_like(cell.W_hy),
        'b_h':  np.zeros_like(cell.b_h),
        'b_y':  np.zeros_like(cell.b_y),
    }

    # dh_next carries the gradient from future time steps
    dh_next = np.zeros_like(hidden_states[0])

    # Loop backward through time
    for t in reversed(range(len(caches))):
        x_t, h_prev, h_next = caches[t]
        target = targets[t]

        # --- Output gradient ---
        # Compute softmax probabilities
        logits = cell.W_hy @ h_next + cell.b_y
        probs = softmax(logits)

        # dL/d(logits) = probabilities - one_hot(target)
        # This is the softmax + cross-entropy gradient combined
        dy = probs.copy()
        dy[target, 0] -= 1.0  # subtract 1 from the correct class

        # Gradients for output weights
        grads['W_hy'] += dy @ h_next.T
        grads['b_y'] += dy

        # --- Hidden state gradient ---
        # Combine gradient from output and from future time steps
        dh = cell.W_hy.T @ dy + dh_next

        # Backprop through tanh: tanh'(z) = 1 - tanh(z)^2
        dh_raw = dh * (1 - h_next ** 2)

        # Gradients for input and recurrent weights
        grads['W_xh'] += dh_raw @ x_t.T
        grads['W_hh'] += dh_raw @ h_prev.T
        grads['b_h']  += dh_raw

        # Pass gradient to previous time step
        dh_next = cell.W_hh.T @ dh_raw

    # ----- Gradient clipping -----
    # RNNs suffer from "exploding gradients" — gradients can grow
    # exponentially during BPTT. Clipping prevents this.
    for key in grads:
        np.clip(grads[key], -clip_value, clip_value, out=grads[key])

    return grads


# ---------------------------------------------------------------------------
# 5. TRAINING — the full training loop
# ---------------------------------------------------------------------------

def train(rnn: RNN, data: str, char_to_idx: dict, idx_to_char: dict,
          seq_length: int = 25, learning_rate: float = 0.1,
          num_epochs: int = 100, print_every: int = 10):
    """
    Train the RNN as a character-level language model.

    The task: given characters 0..t, predict character t+1.
    """
    vocab_size = len(char_to_idx)
    n = len(data)
    smooth_loss = -np.log(1.0 / vocab_size) * seq_length  # initial loss

    for epoch in range(num_epochs):
        # Reset hidden state at start of each epoch
        h_prev = np.zeros((rnn.hidden_size, 1))

        total_loss = 0
        num_batches = 0

        # Slide a window over the text
        for i in range(0, n - seq_length, seq_length):
            # Prepare input sequence and targets
            input_chars = data[i:i + seq_length]
            target_chars = data[i + 1:i + seq_length + 1]

            # Convert characters to one-hot vectors
            inputs = []
            targets = []
            for ch_in, ch_out in zip(input_chars, target_chars):
                x = np.zeros((vocab_size, 1))
                x[char_to_idx[ch_in]] = 1.0
                inputs.append(x)
                targets.append(char_to_idx[ch_out])

            # --- Forward pass ---
            # Override initial hidden state for continuity across batches
            cell = rnn.cell
            outputs = []
            hidden_states = [h_prev]
            caches = []
            h = h_prev

            for t in range(len(inputs)):
                h, y_t, cache = cell.forward(inputs[t], h)
                outputs.append(y_t)
                hidden_states.append(h)
                caches.append(cache)

            # Compute loss
            loss = sum(
                cross_entropy_loss(outputs[t], targets[t])
                for t in range(len(outputs))
            )

            # --- Backward pass (BPTT) ---
            grads = bptt(cell, caches, hidden_states, targets)

            # --- Update weights (SGD) ---
            for param_name in ['W_xh', 'W_hh', 'W_hy', 'b_h', 'b_y']:
                param = getattr(cell, param_name)
                param -= learning_rate * grads[param_name]

            # Carry hidden state forward for next batch
            h_prev = hidden_states[-1]

            total_loss += loss
            num_batches += 1

        avg_loss = total_loss / num_batches
        smooth_loss = 0.999 * smooth_loss + 0.001 * avg_loss

        if (epoch + 1) % print_every == 0:
            # Generate a sample to show progress
            sample = generate(rnn, data[0], 100, char_to_idx, idx_to_char)
            print(f"Epoch {epoch+1:3d} | Loss: {smooth_loss:.4f} | Sample: {sample!r}")


# ---------------------------------------------------------------------------
# 6. TEXT GENERATION — let the RNN "speak"
# ---------------------------------------------------------------------------
#
# After training, we can generate text by:
# 1. Feed the network a seed character
# 2. Get the output probability distribution
# 3. Sample the next character from that distribution
# 4. Feed that character back as input
# 5. Repeat!

def generate(rnn: RNN, seed_text: str, length: int,
             char_to_idx: dict, idx_to_char: dict,
             temperature: float = 0.8) -> str:
    """
    Generate text character by character.

    Args:
        seed_text: initial text to prime the network
        length: how many characters to generate
        temperature: controls randomness (lower = more predictable)
    """
    vocab_size = len(char_to_idx)
    h = np.zeros((rnn.hidden_size, 1))
    result = seed_text

    # Prime the network with the seed text
    for ch in seed_text:
        x = np.zeros((vocab_size, 1))
        x[char_to_idx[ch]] = 1.0
        h, _, _ = rnn.cell.forward(x, h)

    # Generate new characters
    for _ in range(length):
        # Get probability distribution for next character
        logits = rnn.cell.W_hy @ h + rnn.cell.b_y
        probs = softmax(logits / temperature)  # temperature scales randomness

        # Sample from the distribution
        idx = np.random.choice(vocab_size, p=probs.flatten())
        result += idx_to_char[idx]

        # Feed the sampled character back in
        x = np.zeros((vocab_size, 1))
        x[idx] = 1.0
        h, _, _ = rnn.cell.forward(x, h)

    return result


# ---------------------------------------------------------------------------
# 7. DEMO — put it all together
# ---------------------------------------------------------------------------

def main():
    # A small training text (keep it tiny for quick demo)
    text = "hello world! this is a simple rnn learning to predict text. "
    text += "recurrent neural networks process sequences one step at a time. "

    # Build vocabulary
    chars = sorted(set(text))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for ch, i in char_to_idx.items()}
    vocab_size = len(chars)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Training text length: {len(text)} characters")
    print(f"Vocabulary: {chars!r}\n")

    # Create RNN
    hidden_size = 64
    rnn = RNN(input_size=vocab_size, hidden_size=hidden_size, output_size=vocab_size)

    # Train
    print("Training...")
    train(rnn, text, char_to_idx, idx_to_char,
          seq_length=20, learning_rate=0.1,
          num_epochs=200, print_every=25)

    # Generate some text
    print("\n--- Generated text ---")
    for temp in [0.2, 0.5, 0.8]:
        sample = generate(rnn, "h", 80, char_to_idx, idx_to_char, temperature=temp)
        print(f"  temp={temp}: {sample!r}")


if __name__ == "__main__":
    main()
