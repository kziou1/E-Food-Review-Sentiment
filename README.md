# Sentiment Analysis of efood Reviews in Volos

A team project for ECE 461 (Machine Learning, University of Thessaly) by Kostandin Ziu and Georgios Garoufalis. The goal is to detect negative food-delivery reviews from their text, using 5,749 reviews of shops in Volos. A review is negative if its lowest star rating is below 3.

## What we compared

- Bag of words, TF-IDF, VADER scores and Ollama embeddings, each with Naive Bayes, Logistic Regression, SVC, Random Forest, XGBoost and an MLP
- A local LLM (qwen2.5:7b), zero-shot and with retrieved examples

## Results

F1 of the negative class on 1,149 test reviews:

| Representation | Best model | F1 |
|---|---|---|
| TF-IDF | MLP | 0.862 |
| Ollama embeddings | XGBoost | 0.849 |
| Bag of words | Naive Bayes | 0.808 |
| VADER scores | XGBoost | 0.661 |

On a sample of 300 test reviews, the LLM reached 0.54 to 0.61, lower than the TF-IDF and embedding models. We recommend TF-IDF with Logistic Regression (F1 0.838), which is fast and easy to explain. The full analysis is in [the report](report/report.pdf).

## Data

The reviews are not included, because the file contains personal data. To run the notebook, you need your own `efood.csv` with the same columns.

## How to run

1. `pip install -r requirements.txt`
2. For the embeddings and the LLM, install [Ollama](https://ollama.com) and run `ollama pull nomic-embed-text` and `ollama pull qwen2.5:7b`.
3. `jupyter lab sentiment_analysis.ipynb`

The notebook is based on the course's starter notebook.
