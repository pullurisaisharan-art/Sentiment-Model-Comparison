# Week 4 - Sentiment Model Comparison

This project compares a TF-IDF and logistic regression model with the pretrained
DistilBERT sentiment model in a Streamlit movie-review app.

## Files

- `Week4_Comparison.ipynb` reconstructs the held-out split and compares both models.
- `app.py` provides single-review, batch CSV and side-by-side comparison modes.
- `sentiment_pipeline.joblib` is the saved Week 2 model.
- `sample_reviews_20.csv` contains example reviews for the batch demo.
- `requirements.txt` lists the app dependencies.

For the notebook, upload the original 50,000-row `IMDB Dataset.csv` and
`sentiment_pipeline.joblib` in Colab when prompted.

## Run locally on Windows

Use Python 3.12. In PowerShell, open this project folder and run each command.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address shown in PowerShell. Keep PowerShell open while the app runs.
The first comparison downloads the DistilBERT model from Hugging Face and needs internet.

## Evaluation

The notebook rebuilds the Week 1 split using the original 50,000-row IMDb CSV,
cleaned-text deduplication, stratification and random state 42. It samples 300
reviews from the held-out test set with random state 42. Both models receive the
same raw reviews. Each is warmed up and timed one review at a time on CPU, excluding
model loading. DistilBERT truncates inputs to 512 tokens. The pretrained model was
fine-tuned on SST-2, so possible overlap in movie-review sources is a limitation.
The transformer is [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).

Run the notebook and replace the placeholder Results and Findings sections with
the contents of `README_results.md` from `week4_results.zip`.

## Results

| Model | Reviews | Accuracy | Mean ms/review |
| --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 300 | 88.33% | 1.37 |
| DistilBERT | 300 | 85.33% | 543.21 |

## Findings

TF-IDF + Logistic Regression had the higher accuracy on these 300 reviews. TF-IDF + Logistic Regression had the lower mean inference time on this CPU. DistilBERT truncates long inputs to 512 tokens, which can omit later context.

## Screenshots and demo

Add a screenshot of the side-by-side comparison as `screenshots/compare.png`.
Record a roughly 60-second demo showing a single review, CSV analysis and comparison.
Add a link to the video here after recording.

## Next steps

Test additional examples, including long reviews and mixed opinions, and measure
performance on a separate dataset.
