# Movie Review Sentiment Analysis (IMDB + Hinglish)

Fine-tuned DistilBERT for IMDB sentiment (93.1% test accuracy vs 88.3% for a TF-IDF baseline), used error analysis to find that long reviews were being truncated, and extended the work to Hinglish with an honest, video-grouped cross-validation. The IMDB model runs fully in the browser via ONNX and Transformers.js.

| Experiment | Result |
|---|---|
| IMDB, TF-IDF + LR | 88.3% |
| IMDB, DistilBERT (256 tokens) | 91.4% ± 0.13 (3 seeds) |
| IMDB, DistilBERT (512 tokens) | **93.1% ± 0.13** (3 seeds) |
| Hinglish, XLM-RoBERTa (5-fold CV, macro-F1) | 0.595 vs 0.541 for English-only DistilBERT |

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
4. **Deployment:** exported to ONNX, quantized to int8 (67 MB), and served via Transformers.js in a static Hugging Face Space

## Results (25,000 test reviews)

| Model | Accuracy |
|---|---|
| TF-IDF + Logistic Regression | 88.3% |
| DistilBERT (max_length=256) | 91.4% ± 0.13 (3 seeds) |
| DistilBERT (max_length=512) | **93.1% ± 0.13** (3 seeds) |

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

## Robustness
To check that the 256 vs 512 gap is not a seed or batch-size artefact, I retrained both settings with 3 seeds (42, 43, 44), the same effective batch size (16), and evaluated on all 25,000 test reviews.

| max_length | Run accuracies | Mean ± std |
|---|---|---|
| 256 | 91.27, 91.52, 91.37 | 91.39% ± 0.13 |
| 512 | 92.98, 93.23, 93.19 | 93.13% ± 0.13 |

The ~1.7 point gap is more than 10x the seed-to-seed standard deviation, so the improvement from longer context looks real. Re-running the same seed on a GPU can still shift accuracy by about 0.1 point (non-deterministic fp16 training).

## Stress tests (hand-written sentences)

To see where the model breaks, I wrote 32 short reviews in six categories and ran the 512-token model on them. I wrote and labelled them myself, so this is a small probe, not a benchmark, and each category has only 4-8 sentences.

| Category | Correct / total |
|---|---|
| Negation ("not good", "wouldn't recommend") | 8 / 8 |
| Typos and informal text | 6 / 6 |
| Plain positive/negative (control) | 4 / 4 |
| Mixed / contrast ("great cast, dull script") | 5 / 6 |
| Hinglish (out of domain) | 3 / 4 |
| **Sarcasm** | **1 / 4** |

The five failures:

| Text | True | Predicted | Confidence |
|---|---|---|---|
| "Oh great, another two hours of my life I will never get back." | Neg | Pos | 0.994 |
| "I just love paying for a ticket to watch people yell at each other for two hours." | Neg | Pos | 0.980 |
| "What a fantastic way to put me to sleep." | Neg | Pos | 0.996 |
| "Looks gorgeous, feels empty, and I would not watch it again." | Neg | Pos | 0.786 |
| "Ye movie ekdum bakwaas thi, paisa barbaad" (Hinglish) | Neg | Pos | 0.908 |

Sarcasm was the clear weak spot, and the model was very confident when wrong. Negation, which I expected to be hard, was fine on these 8 sentences, but that is too few to conclude anything general.

## Calibration

The demo shows probabilities like "99.8% Positive". Are they trustworthy? I checked on a random sample of 2,000 test reviews (not the full 25,000, because no GPU was available that day) using the fp32 512-token model. Sample accuracy was 92.15%.

| Confidence bin | Reviews | Mean confidence | Actual accuracy |
|---|---|---|---|
| 0.50-0.70 | 24 | 0.581 | 0.458 |
| 0.70-0.90 | 38 | 0.822 | 0.395 |
| 0.90-0.99 | 167 | 0.970 | 0.695 |
| 0.99-1.00 | 1,771 | 0.998 | 0.960 |

Expected calibration error (ECE, lower is better): **0.0655**. The model is over-confident: when it says 99%+, it is right about 96% of the time, and in the 0.90-0.99 bin it is right only 70% of the time.

**Temperature scaling** (dividing logits by a fitted T) fixes much of this without changing predictions. I fitted T on one half of the sample and applied it to the other half, then swapped (T came out at about 2.0 and 2.1).

| Confidence bin | Reviews | Mean confidence | Actual accuracy |
|---|---|---|---|
| 0.50-0.70 | 45 | 0.591 | 0.444 |
| 0.70-0.90 | 171 | 0.838 | 0.661 |
| 0.90-0.99 | 1,784 | 0.953 | 0.959 |

ECE drops from 0.0655 to **0.0232**. Lower-confidence bins are still over-confident (for example 0.84 confidence vs 0.66 accuracy), but they hold few reviews, so the sample is noisy there.

Caveats: a 2,000-review sample; ECE depends somewhat on binning; this is the fp32 model, while the live demo runs the int8 version, which I did not calibrate; and the demo displays the unscaled probabilities. Scaling does not fix wrong predictions such as the sarcasm failures above, it only makes the confidence more honest.

## Hinglish extension

Does an English-only model transfer to Hinglish (Hindi written in Roman script, mixed with English)? I compared it against a multilingual model on a small Hinglish YouTube-comment dataset.

**Data:** [`shae2977/hinglish-youtube-sentiments-dataset`](https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset) by shae2977 (CC BY 4.0), 3,190 Hinglish YouTube comments, 3 classes (Positive / Negative / Neutral), from 23 videos.

**Setup:** 5-fold cross-validation grouped by video, so comments from the same video never appear in both train and test. Same fixed settings for all transformers (4 epochs, lr 2e-5, max_length 128), no hyperparameter tuning, one seed per model.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| DistilBERT (English-only) | 57.6% ± 4.5 | 0.541 ± 0.073 |
| TF-IDF (char n-grams) + LR | 62.8% ± 4.8 | 0.575 ± 0.042 |
| XLM-RoBERTa-base (multilingual) | 62.8% ± 4.1 | **0.595 ± 0.065** |

**Findings**
- XLM-RoBERTa beat English-only DistilBERT in all 5 folds (about +0.05 macro-F1 on average).
- A simple character n-gram baseline also beat DistilBERT and was close to XLM-RoBERTa (the difference is smaller than the fold-to-fold spread), so I do not claim XLM-RoBERTa is clearly better than it.
- A single 80/20 split gave a more optimistic 69.7% for XLM-RoBERTa; cross-validation gave 62.8%, so I report the cross-validated numbers.

### Error analysis (XLM-RoBERTa, predictions pooled over the 5 folds)

Every comment is predicted once, by the fold where it was in the test set (one seed). Pooled accuracy is 63.6%; the 62.8% above is the mean of per-fold accuracies from a separate run.

| True \ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| Negative (1,427) | 1,012 | 200 | 215 |
| Neutral (770) | 325 | 372 | 73 |
| Positive (993) | 288 | 60 | 645 |

- **Neutral is the weakest class** (F1 0.53, recall 0.48). Negative looked weakest on my first single split, but that split had only 62 Negative comments.
- **The model over-predicts Negative** (1,625 predicted vs 1,427 true). The two largest error types, Neutral → Negative (325) and Positive → Negative (288), make up 53% of all errors.
- **Very short comments are hardest:** 45% error on 1-3 word comments vs 33-38% for longer ones.
- **No Devanagari in the data:** all 3,190 comments are Roman script, so Devanagari input is untested.

Patterns from reading a random sample of 24 errors (my reading, not tested):
- Neutral banter or timestamped reactions with 😂 are often pushed to Negative, e.g. "04:54 yahan PJ pighal geya😂😂".
- Many Negative → Positive errors praise the movie but criticise the YouTuber, e.g. "...bhoot bangla ek achhi movie h.....yogi bhai tumse ye umeed nhi thi". The target of the sentiment (movie vs creator) is ambiguous, so some labels are debatable.
- Some are plain model errors, e.g. an angry comment full of 🤬 predicted Positive.

**Caveats**
- Only 3,190 comments from 23 videos; results vary a lot between folds.
- Neutral is the hardest class (F1 0.53 pooled over folds).
- No hyperparameter tuning; DistilBERT may be undertrained at 4 epochs.
- Labels come from a single annotator (per the dataset card), so some label noise is likely.
- The data covers entertainment-domain comments only, so results may not transfer to news or sports.

## Key decisions

- **Baseline first.** A TF-IDF + Logistic Regression model gave 88.3%, so any gain from DistilBERT is measured against something real.
- **Error analysis before tuning.** Error grew with review length (about 6-7% under 200 words vs about 17% above 500), and 256 tokens is roughly 190-200 words. That pointed to truncation, so I tested `max_length=512` instead of guessing at other changes.
- **Multiple seeds, same batch size.** My first 512 run used a different batch size, so I reran both settings with 3 seeds at the same effective batch size (16) to check the gap was not an artefact.
- **Video-grouped cross-validation for Hinglish.** Comments under one video are similar, so a random split would leak. Grouping by video keeps each video entirely in train or test.
- **Macro-F1 alongside accuracy.** Hinglish classes are imbalanced, and the label mix of the test folds differed from the full dataset.
- **Browser deployment with ONNX.** The free Hugging Face tier offered only static Spaces when I deployed, so I exported to ONNX and ran the model client-side with Transformers.js.
- **Quantized the browser model.** Dynamic int8 quantization shrank the ONNX model from 268 MB to 67 MB. On a random sample of 600 test reviews, accuracy was 92.7% (fp32) vs 92.8% (int8) and the two models agreed on 98.5% of predictions. This is a small-sample check, not a full test-set evaluation. On a Colab CPU, int8 was not noticeably faster, so the gain is download size. The live demo uses the int8 model.

## What didn't work

- **A single split was too optimistic.** XLM-RoBERTa scored 69.7% on one 80/20 split but 62.8% on average across 5 video-grouped folds.
- **No clear winner against a simple baseline.** On Hinglish, a character n-gram TF-IDF model matched XLM-RoBERTa on accuracy and was within the fold-to-fold spread on macro-F1.
- **The `optimum` ONNX exporter broke.** It conflicted with other packages in Colab, so I exported with `torch.onnx.export` directly and sanity-checked the result on a sample sentence.
- **Gradio on Spaces was not free.** I switched to a static Space with Transformers.js.
- **Same seed, slightly different result.** Re-running the same seed on a GPU moved accuracy by about 0.1 point (non-deterministic fp16), so I report means over seeds.

## Limitations
- The deployed IMDB model and demo are English only. Hinglish is covered separately in the Hinglish extension (`notebook_hinglish.ipynb`), which has no browser demo.
- The IMDB comparison uses 3 seeds per setting; the Hinglish experiments use 5-fold cross-validation with one seed per model.
- The error-analysis tables above come from the original single run, before the multi-seed check.
- Sarcasm is a clear weakness: on my 4 hand-written sarcastic sentences the model was wrong 3 times, each with at least 98% confidence (small probe, see Stress tests).
- The model is over-confident: on a 2,000-review sample it was right about 96% of the time when it reported 99%+ confidence (ECE 0.066). The demo shows these raw probabilities.

## Tech stack
Python, scikit-learn, PyTorch, Hugging Face Transformers (DistilBERT, XLM-RoBERTa), ONNX, Transformers.js, Google Colab (T4 GPU).
## How to run
- `notebook.ipynb`: IMDB sentiment (baseline, DistilBERT, 3-seed robustness, error analysis, ONNX export)
- `notebook_hinglish.ipynb`: Hinglish extension (5-fold cross-validation and error analysis)
- `notebook_checks.ipynb`: stress tests and calibration of the IMDB model

Open any notebook in Google Colab, select a T4 GPU, and run the cells in order. The calibration cell also runs on CPU (slower).

Dependencies are listed in `requirements.txt`; Colab already includes most of them.
