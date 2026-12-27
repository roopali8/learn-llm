# Neural Networks: Zero to Hero — Learning Guide

This guide is an original set of study notes and exercises based on Andrej Karpathy's **Neural Networks: Zero to Hero** course. Use the linked lectures for instruction; use this file to organize practice and keep your own notes.

- Course page: <https://karpathy.ai/zero-to-hero.html>
- Suggested background: comfortable Python programming and introductory calculus (especially derivatives).
- Main goal: build intuition by implementing neural networks and language models, then progress to a small GPT-style Transformer.

## How to study

For each lecture, pause often and reproduce the code yourself. Keep a notebook or commit small, runnable experiments. Record tensor shapes, loss values, mistakes, and what changed when you modified an experiment. Prefer understanding a small working implementation over copying a long one.

## Learning sequence

### 1. Backpropagation with micrograd — 2h 25m

**Lecture:** [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)

Start with scalar computations and a tiny automatic-differentiation engine. Learn how a forward computation forms a graph, how the chain rule sends derivatives backward, and how gradient descent updates parameters.

**Practice**

- Implement a scalar value type that tracks parents and local derivatives.
- Implement a backward pass over the graph in reverse topological order.
- Train a small multilayer perceptron on a toy classification task.
- Check a few analytic gradients against finite-difference estimates.

**Checkpoint:** Explain how a parameter's gradient reflects its effect on the final loss.

### 2. Language modeling with makemore — 1h 57m

**Lecture:** [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpag7D2o)

Build a character-level model that predicts the next character. This introduces the language-modeling loop: encode examples, predict a next token, measure loss, update parameters, and sample from the model.

**Practice**

- Implement a count-based bigram model.
- Compute negative log-likelihood for observed sequences.
- Sample names or other short strings and compare outputs with the training data.
- Inspect how tensor indexing and dimensions affect the computation.

**Checkpoint:** Describe the difference between training on the next token and sampling one token at a time at inference.

### 3. MLP language model — 1h 15m

**Lecture:** [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I)

Replace the bigram table with an embedding-based multilayer perceptron. Use a fixed context of preceding characters to predict the next one. Learn the practical training workflow, including data splits, learning rates, hyperparameters, and overfitting.

**Practice**

- Create training, development, and test splits.
- Implement embeddings, a hidden layer, logits, and cross-entropy loss.
- Tune the learning rate and compare train versus development loss.
- Generate samples and note which errors come from limited context or limited data.

**Checkpoint:** Explain why held-out data is needed when selecting a model or training setup.

### 4. Activations, gradients, and BatchNorm — 1h 55m

**Lecture:** [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc)

Study the scale and distribution of activations and gradients through a multilayer network. Learn why poorly scaled signals can make optimization difficult and how normalization can stabilize training.

**Practice**

- Plot activation and gradient distributions across layers.
- Observe what happens when initialization or learning rate is changed substantially.
- Add BatchNorm and compare training behavior.
- Keep a short diagnostic checklist for unhealthy training runs.

**Checkpoint:** Use a plot or statistic to support a claim about how a network is training.

### 5. Manual backpropagation through an MLP — 1h 55m

**Lecture:** [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI)

Derive and implement gradients for the components of a tensor-based MLP without calling automatic differentiation for the full loss. This makes the chain rule concrete at the level of batches and matrices.

**Practice**

- Derive gradients for cross-entropy, a linear layer, tanh, BatchNorm, and embeddings.
- Compare manual gradients with PyTorch autograd on the same small batch.
- Check tensor shapes at each step and explain what each dimension means.

**Checkpoint:** Trace a gradient from the loss back to an embedding or weight matrix.

### 6. A deeper character model with WaveNet ideas — 56m

**Lecture:** [Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0)

Expand the MLP's receptive field and depth using a hierarchical arrangement of features. Practice managing tensor shapes and modular code as the model becomes more complex.

**Practice**

- Extend the context size and make the hidden computation hierarchical.
- Write down the shape of each intermediate tensor.
- Compare parameter counts and validation loss with the earlier MLP.
- Refactor repeated computations into clear modules.

**Checkpoint:** Explain how a model can use a longer context without flattening every input into one very large dense layer.

### 7. Build GPT from scratch — 1h 56m

**Lecture:** [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)

Move from fixed-context MLPs to a decoder-only Transformer. Study token and position representations, causal self-attention, multi-head attention, residual paths, normalization, feed-forward layers, and autoregressive generation.

**Practice**

- Implement a small causal self-attention module and test that future tokens cannot affect earlier outputs.
- Stack Transformer blocks into a decoder-only model.
- Train a small model on a compact text corpus and track training and validation loss.
- Generate text with temperature and sampling controls.

**Checkpoint:** Draw one Transformer block and explain how information moves through attention and the residual path.

### 8. Build a GPT tokenizer — 2h 13m

**Lecture:** [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE)

Treat tokenization as its own data-processing and modeling component. Learn how byte-pair encoding (BPE) builds a vocabulary and how an encoder maps text to token IDs while a decoder maps IDs back to text.

**Practice**

- Implement a minimal BPE merge loop on a small text sample.
- Write `encode()` and `decode()` and test round trips.
- Inspect how whitespace, punctuation, numbers, and uncommon strings split into tokens.
- Compare sequence lengths under different vocabularies.

**Checkpoint:** Explain why tokenization affects context length, training examples, and text handling.

## Suggested milestones

| Stage | Evidence of progress |
| --- | --- |
| After micrograd | Your scalar autodiff engine trains a small network. |
| After makemore | You can train and sample from a next-character model. |
| After the MLP and diagnostics lectures | You can read loss curves and inspect activations and gradients. |
| After the manual backprop and WaveNet lectures | You can derive gradients and reason about deeper tensor computations. |
| After GPT | You can train a small decoder-only Transformer and generate text. |
| After tokenizer | You can explain and test the text-to-token pipeline. |

## A practical weekly routine

1. Watch a small section, then close the video and reproduce that idea from memory.
2. Run the smallest experiment that tests the concept.
3. Save a plot, sample, or gradient check as evidence.
4. Write a short explanation in your own words.
5. Commit the working code and notes before moving to the next topic.

## Self-check questions

- What does the loss measure for a next-token model?
- How does the chain rule connect an early operation to the final loss?
- Why can training loss improve while generalization gets worse?
- What do the dimensions of an embedding, attention, or batch tensor represent?
- What does a causal mask prevent?
- How do token IDs relate to text, and what information may be lost or awkwardly represented by a tokenizer?
- Which experiment would help distinguish a data issue from an optimization issue?

## Attribution and source

The lecture order and topics above follow the course syllabus at [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), by Andrej Karpathy. This file paraphrases the curriculum as a learning guide and adds independent practice prompts; consult the original page for the instructor's full descriptions and current course details.
