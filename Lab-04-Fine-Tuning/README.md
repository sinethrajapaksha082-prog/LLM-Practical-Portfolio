# Lab 04 — Fine-tuning with LoRA / QLoRA

## Objective
Compare instruction-following behaviour before and after parameter-efficient supervised fine-tuning.

## Implementation
The selected model is Qwen2.5-0.5B-Instruct. The script reports GPU name and memory, uses the model chat template and masks prompt labels so the supervised loss targets the assistant response. PEFT trains low-rank query/value adapters; optional QLoRA applies NF4 four-bit quantisation. A standard Hugging Face Trainer with explicit response-only labels is used instead of TRL SFTTrainer. `dataset/train.jsonl` contains 32 invented ByteCare FAQ pairs, and `test.json` contains six unseen paraphrases of known facts. This measures paraphrase retention, not generalisation to new facts. The fictional store policies are not real business information.

```sh
pip install -r requirements.txt
python fine_tune.py
# On a supported CUDA GPU, optionally:
python fine_tune.py --qlora
```

## Results and evidence
Dataset creation is complete. Model downloads and training were not possible here. No GPU specification, fine-tuning loss, before/after answers or accuracy is claimed. On execution, `results/comparison.json`, `training_log.json` and adapter files will be produced. The keyword check is a coarse proxy; manually assess factual correctness, unsupported claims and whether the answers are helpful.

## Observations and learning outcomes
LoRA reduces trainable parameter count; quantisation reduces base weight storage but does not remove all GPU memory requirements. A small FAQ corpus risks overfitting and may degrade general abilities. Evaluate identical prompts and settings, retain the original model and avoid treating a few paraphrases as proof of broad performance.

Sources: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct ; https://huggingface.co/docs/peft ; https://arxiv.org/abs/2106.09685 ; https://arxiv.org/abs/2305.14314 .
