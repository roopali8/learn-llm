import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.ReLU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x, mask):
        normalized = self.attention_norm(x)
        x = x + self.attention(normalized, normalized, normalized, attn_mask=mask, need_weights=False)[0]
        return x + self.feed_forward(self.feed_forward_norm(x))


class CharacterModel(nn.Module):
    def __init__(self, vocab_size, context, width=64, heads=4, layers=2):
        super().__init__()
        self.context = context
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)

    def forward(self, indices):
        length = indices.size(1)
        x = self.tokens(indices) + self.positions(torch.arange(length, device=indices.device))
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=indices.device), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.output(self.norm(x))

    @torch.no_grad()
    def generate(self, indices, count):
        for _ in range(count):
            logits = self(indices[:, -self.context :])[:, -1, :]
            next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            indices = torch.cat((indices, next_token), dim=1)
        return indices


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train a tiny character-level transformer on a UTF-8 text file.")
    parser.add_argument("--input", type=Path, required=True, help="training text file")
    parser.add_argument("--steps", type=positive_int, default=200)
    parser.add_argument("--context", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8")
    characters = sorted(set(text))
    if len(text) <= args.context or len(characters) < 2:
        parser.error("input must contain at least two distinct characters and be longer than the context")

    torch.manual_seed(42)
    torch.set_num_threads(1)
    encode = {character: index for index, character in enumerate(characters)}
    data = torch.tensor([encode[character] for character in text], dtype=torch.long)
    model = CharacterModel(len(characters), args.context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    for step in range(args.steps):
        starts = torch.randint(len(data) - args.context, (args.batch_size,))
        x = torch.stack([data[start : start + args.context] for start in starts])
        y = torch.stack([data[start + 1 : start + args.context + 1] for start in starts])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(characters)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == args.steps:
            print(f"step {step + 1}: loss {loss.item():.4f}")

    model.eval()
    sample = model.generate(data[:1].reshape(1, 1), 200)[0].tolist()
    print("\nGenerated text:\n" + "".join(characters[index] for index in sample))


if __name__ == "__main__":
    main()
