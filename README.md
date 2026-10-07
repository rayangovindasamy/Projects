# Language Detection with a Character-Level GRU

A deep learning model that identifies the language of a piece of text. It is built in PyTorch and treats text as a sequence of characters, so it needs no word dictionaries or language-specific rules. This was my final project for COMP 316 (Natural Language Processing) at the University of KwaZulu-Natal.

**Result:** ~98% accuracy across multiple language classes.

---

## How it works

```
Raw text → clean → character indices → embedding → GRU → linear layer → language
```

1. **Preprocessing:** remove punctuation and digits, lowercase everything.
2. **Encoding:** each character is mapped to an integer index. Inputs are truncated or padded to 150 characters.
3. **Model:** a character embedding (64 dimensions) feeds a single-layer GRU (128 hidden units). The final hidden state goes through a linear layer that outputs one score per language.
4. **Training:** Adam optimiser, cross-entropy loss, batch size 32, 5 epochs.

### Why characters instead of words?
Character-level models cope well with unseen words, typos and mixed scripts, and they pick up spelling patterns that are distinctive to each language.

## Evaluation

The notebook reports accuracy and macro F1 on the validation and test sets, with a per-language classification report. It also produces:
- training and validation loss and accuracy curves
- class distribution plots for the train, validation and test sets
- a confusion matrix on the test set

## Dataset

The model expects three CSV files, `train.csv`, `valid.csv` and `test.csv`, each with two columns: `text` and `labels`.

## Getting started

### Run in Google Colab (recommended)
1. Upload the notebook to Google Colab.
2. Upload `train.csv`, `valid.csv` and `test.csv` to `/content/`.
3. Run all cells. A GPU runtime is faster. Training takes roughly 20 to 30 minutes.

### Run locally
```bash
cd project
pip install pandas numpy scikit-learn matplotlib seaborn torch
jupyter notebook
```
Update the file paths in the "Load and Prepare Data" section if your CSVs are not in `/content/`.

## Try it

After training, the notebook predicts the language of ten sample sentences (English, French, Spanish, German, Italian, Portuguese, Arabic, Chinese, Hindi and Russian) and then asks you to type your own:

```python
predict_language("Le soleil brille et les oiseaux chantent dans le jardin.")
# → French
```



## Settings

| Parameter | Value |
|---|---|
| Max sequence length | 150 characters |
| Embedding size | 64 |
| GRU hidden size | 128 |
| Batch size | 32 |
| Epochs | 5 |
| Learning rate | 0.001 |

## Limitations and future work
- Very short inputs (a single word or two) are harder to classify.
- Closely related languages can be confused. The confusion matrix shows which ones.
- Ideas to try: a bidirectional GRU, more epochs with early stopping, and comparing against an LSTM or a Transformer baseline.

## Tech stack
Python · PyTorch · scikit-learn · pandas · NumPy · Matplotlib · Seaborn · Google Colab

## Author
**Rayan Govindasamy**
Computer Science graduate, University of KwaZulu-Natal
rayangovindasamy1203@gmail.com
