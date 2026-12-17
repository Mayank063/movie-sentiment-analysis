# Movie Review Sentiment Analysis (IMDB)

Classifying movie reviews as positive or negative, comparing a classical baseline against a fine-tuned DistilBERT, and analysing where and why the model fails.

![Demo](demo.png)

- **Code:** https://github.com/Mayank063/movie-sentiment-analysis
- **Live demo (runs in your browser):** https://huggingface.co/spaces/MayankGupta063/movie-sentiment
- **Model:** https://huggingface.co/MayankGupta063/movie-sentiment-distilbert-512

## Dataset
IMDB movie reviews: 25,000 train and 25,000 test, balanced (50% positive, 50% negative). Loaded from Hugging Face (`stanfordnlp/imdb`).

## Approach
1. **Baseline:** TF-IDF (50k features, unigrams + bigrams) + Logistic Regression
2. **DistilBERT (max_length=256):** fine-tuned for 2 epochs on the full train set
3. **DistilBERT (max_length=512):** same setup with longer context, after error analysis suggested truncation was hurting
4. **Deployment:** exported to ONNX and served via Transformers.js in a static Hugging Face Space

## Results (25,000 test reviews)

| Model | Accuracy |
|---|---|
| TF-IDF + Logistic Regression | 88.3% |
| DistilBERT (max_length=256) | 91.4% |
| DistilBERT (max_length=512) | **93.1%** |

## Error analysis
Error rate rose sharply with review length for the 256-token model, which suggested that truncation was cutting off the final verdict of long reviews.

| Review length (words) | Error (256) | Error (512) |
|---|---|---|
| 0-100 | 6.8% | 6.8% |
| 100-200 | 6.3% | 6.2% |
| 200-300 | 8.2% | 6.6% |
| 300-500 | 13.9% | 8.1% |
| 500+ | 17.2% | 10.3% |

Increasing `max_length` to 512 improved long reviews the most, while short reviews were unchanged. Error on 500+ word reviews is still higher than on short ones, so mixed opinions and plot summaries likely also contribute.

Other observations:
- The two models make different mistakes: on the 256 run, DistilBERT was right where the baseline was wrong on 1,921 reviews, and the reverse on 1,148.
- Some errors look like label noise or sarcasm (e.g. a review calling a film "one of the best" labelled negative).

## Limitations
- English only. Hindi/Hinglish is not supported (English-only tokenizer and training data).
- Each model was trained once (single seed), and the 512 run also used a smaller batch size (8 vs 16), so the exact gap may vary by about a point.
- Sarcasm and mixed reviews remain hard.

## Tech stack
Python, scikit-learn, PyTorch, Hugging Face Transformers, ONNX, Transformers.js, Google Colab (T4 GPU).

## How to run
- `notebook.ipynb`: IMDB sentiment (baseline, DistilBERT, error analysis, ONNX export)
- `notebook_hinglish.ipynb`: Hinglish extension (5-fold cross-validation)

Open either notebook in Google Colab, select a T4 GPU, and run the cells in order.
