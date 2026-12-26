# Learn to build a language model

Train a tiny GPT-style, character-level language model from scratch in Python.
It learns to predict the next character in your text and then samples characters
one at a time. This is a teaching model, not a production-scale LLM: it trains on
CPU, has a short context, and will not produce ChatGPT-quality answers.

## Get started

Use Python 3.10 or newer and install PyTorch in a virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0
```

Create a small training file (or use your own UTF-8 text that you have permission
to use):

```sh
python -c "from pathlib import Path; Path('input.txt').write_text('The little robot learns to write. The robot reads and learns.\\n' * 100, encoding='utf-8')"
python train.py --input input.txt
```

The script prints training loss and a sample of generated text. Loss measures
how surprised the model is by the next character; it should generally decrease
with training, although individual batches vary. The tiny repeated example will
mostly teach it to imitate those sentences. For more variety, replace it with a
larger text file. Training starts from scratch each time; the model is not saved.
Use `python train.py --help` to see options, such as `--steps 50` for a quicker
run. The input must be longer than the context (32 characters by default) and
contain at least two different characters.

## How it works

1. **Tokenize:** assign each distinct character a number.
2. **Embed:** turn character IDs and their positions into vectors.
3. **Predict:** transformer blocks use causal self-attention, so each position
   can see earlier characters but not future ones, to predict the next character.
4. **Train:** compare predictions with the actual next characters using
   cross-entropy loss, then update the weights with backpropagation.
5. **Generate:** repeatedly sample a next character, feeding the recent
   characters back into the model.

Read `train.py` alongside these steps, then experiment with your own text, the
number of training steps, and the context length. Real LLMs additionally need
much larger datasets and compute, more capable tokenizers, evaluation, and
safety work.