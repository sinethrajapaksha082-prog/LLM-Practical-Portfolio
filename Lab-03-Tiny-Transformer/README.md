# Lab 03 — Developing a tiny Transformer

## Objective
Understand next-character prediction, token and positional embeddings, causal attention, feed-forward blocks, residual connections, training and validation perplexity.

## Implementation
`tiny_transformer.py` adapts the supplied classroom scripts (preserved in `notebooks/`) and loads 1,000 TinyStories examples with a seeded 90/10 split. The vocabulary is fitted to training data only; unseen characters map to an unknown token. A causal mask prevents attention to future characters. AdamW, gradient clipping, validation evaluation and temperature sampling are implemented. Two configurations compare one layer/two heads with two layers/four heads; as both factors change, this is not an isolated ablation. The saved checkpoint contains vocabulary, configuration and weights.

```sh
pip install -r requirements.txt
python tiny_transformer.py --smoke
python tiny_transformer.py --epochs 15 --steps 100
```

## Results and evidence
The CPU smoke experiment used repeated classroom-style sentences and two held-out sentence patterns, not TinyStories. The actual run produced:

| Config | Final train loss | Final validation loss | Perplexity |
|---|---:|---:|---:|
| 1 layer / 2 heads | 1.2830 | 1.1542 | 3.1716 |
| 2 layers / 4 heads | 1.0998 | 1.0088 | 2.7423 |

See `results/smoke/` for measured logs, plots, generated samples and small checkpoints. Both models learn repeated patterns, but generated strings remain fragmented. The lower loss of the larger configuration in this run does not prove better story generation or generalisation. The actual TinyStories experiment remains pending due to blocked downloads.

## Observations and learning outcomes
Causal masking protects the language-model objective, positional embeddings preserve token order, and validation perplexity is exp(cross-entropy). Compare coherent story quality alongside perplexity; do not compare character perplexity directly with subword perplexity. Repeat across seeds to assess variability.

Source: supplied Lab 3 Python scripts; https://huggingface.co/datasets/roneneldan/TinyStories ; https://github.com/HandsOnLLM/Hands-On-Large-Language-Models .
