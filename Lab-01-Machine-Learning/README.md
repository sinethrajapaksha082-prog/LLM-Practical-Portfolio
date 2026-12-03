# Lab 01 — Sentiment analysis with traditional machine learning

## Objective
Explore binary sentiment prediction, text cleaning, token representation and supervised evaluation.

## Implementation
`sentiment_analysis.py` downloads the UCI Sentiment Labelled Sentences archive, loads the Amazon, IMDb and Yelp records, removes duplicate texts, normalises case and punctuation, reports frequent terms, stratifies the train/test split and trains independent BOW and TF-IDF logistic regression pipelines. The vectorisers are fitted only on training data, avoiding vocabulary leakage. Metrics include class precision, recall and F1 plus accuracy and confusion matrices.

```sh
pip install -r requirements.txt
python sentiment_analysis.py
# Optional offline diagnostic:
python sentiment_analysis.py --smoke
```

## Results and evidence
The actual UCI archive could not be downloaded in the execution environment. The bundled `dataset/smoke_sample.csv` is an artificial set of 40 short phrases, not UCI data. The real diagnostic run used 30 training and 10 test phrases and produced 0.20 accuracy for both models. See `results/smoke/metrics.json`, preprocessing examples, frequent words, confusion matrices and `results/smoke_run.log`. These results are deliberately not presented as UCI performance.

## Observations and learning outcomes
The tiny diagnostic has limited vocabulary overlap and cannot establish reliable generalisation. Poor test performance illustrates why an adequate dataset and representative split are important. Removing punctuation is simple but can remove expressive cues; negation and context remain challenges for bag-of-words approaches. Compare the real UCI metrics and per-source errors after running the full experiment.

Source: UCI Sentiment Labelled Sentences, https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences . AI-assisted code; see root sources.
