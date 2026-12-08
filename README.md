# How borrowers write: the credit information in loan-request text

AI for Finance capstone (Type A, free application). Author: Kamran Takesh, class MiF AG-1.

**Question.** Holding the credit file fixed, does the way a borrower writes a loan request predict default, and what is that worth to a lender in basis points of net return?

Everything is in one notebook, `lendingclub_text_capstone.ipynb`. It downloads the data, runs the analysis, and writes every table and figure the manuscript uses.

- Repository: https://github.com/no7thing/lendingclub-text-capstone
- [Open the notebook in Google Colab](https://colab.research.google.com/github/no7thing/lendingclub-text-capstone/blob/main/lendingclub_text_capstone.ipynb)

## How to run

**Google Colab (recommended).** Open the notebook, then Runtime > Run all. No GPU is needed. The embedding step of section 4.3 is the slowest part: it took 15 minutes on Colab's High-RAM processor, and a progress bar shows how far it is. The configuration cell holds a link (`EMBED_URL`) to a saved copy of the embedding table, which the notebook downloads in place of that step (see *Saved embedding table*). Apart from that step, a run took 8 minutes on that processor once the loan file had been read.

1. The notebook downloads LendingClub's public loan file from Kaggle with `kagglehub`. If it asks for credentials, run `import kagglehub; kagglehub.login()` with a free Kaggle account, or download the file by hand and set `DATA_PATH` in the configuration cell. In the reported run the file came from Colab's own copy of the dataset.
2. Set `QUICK_RUN = True` in the configuration cell for a fast dry run with fewer trees and fewer bootstrap resamples. Do not report numbers from a quick run.
3. Outputs land in `outputs/tables` (CSV), `outputs/figures` (PNG) and `outputs/results_summary.json`.

**Locally.** `pip install -r requirements.txt`, open the notebook in Jupyter, run all cells. Set the environment variable `LC_DATA_PATH` to a local copy of the file to skip the download.

## Data

| | |
|---|---|
| Source | LendingClub's public loan file, Kaggle mirror `wordsforthewise/lending-club`, file `accepted_2007_to_2018Q4.csv.gz` |
| Sample | Loans issued June 2007 to March 2014, the period with borrower-written descriptions (`desc`) |
| Unit | One row per loan |
| Licence | This repository does not include the data. The licence is shown on the Kaggle page. |

The descriptions are borrowers' own words about their finances. Quote them sparingly, and avoid reproducing any text that could identify a person.

## Saved embedding table

Section 4.3 turns the 123,100 descriptions into a table of 384 numbers each and saves it in `data/` as `embeddings_all-MiniLM-L6-v2_ffaa5f6bbd95.npy` (189 MB). The last part of the name is a fingerprint of the cleaned texts.

The copy from the reported run is attached to [release v1.0](https://github.com/no7thing/lendingclub-text-capstone/releases/tag/v1.0) of this repository (the file is too large for the repository itself), and `EMBED_URL` in the configuration cell points to it. A new run downloads that copy in place of the 15-minute computation. The notebook uses it only when its file name carries the fingerprint of the texts in the run and it holds one row per text. In every other case, and when the link cannot be reached, the notebook computes the table itself. Set `EMBED_URL = None` to compute it in any case.

## What the notebook does

| Section | Content | Outputs |
|---|---|---|
| 1 | Download, load of the sample window | |
| 2 | Cleaning, explicit list of origination-time columns, 12-month default label, text cleaning | T00, T01, F1 |
| 3 | Monthly cash flows per loan and their internal rate of return | |
| 4 | Credit-file features; text features built from psychological constructs; embeddings of each request from a pretrained language model | T02 |
| 5 | In-sample test: logistic regression with the credit file held fixed, odds ratios, Bonferroni adjustment; who writes a description | T03, T04, F2 |
| 6 | Walk-forward validation with an embargo; logistic scorecard and gradient boosting with early stopping, with the word-list features, the embeddings, or both | T05 |
| 7 | Out-of-sample AUC and Brier score; bootstrap interval for the AUC gain; AUC by quarter | T06, T07, T08, F3 |
| 8 | Loan portfolios: the safest 20% within month and grade, pooled IRR and IRR by issue month | T09, T10, T11, F5 |
| 9 | The 20% rule varied; results by year, grade and description length; calibration | T12, T13, T14, F4 |
| 10 | Permutation importance on the test loans | T15, F6 |
| 11 | Headline numbers | `results_summary.json` |

## Design choices

**Label.** Default within 12 months: the loan is eventually charged off and the last payment arrived before month 12. A final-status label would take three to five years to arrive and would bias a model trained on loans that had already ended.

**Look-ahead and leakage controls.**
- Features come only from `ORIGINATION_COLS`, an explicit list of fields known when the loan was listed. Payments, recoveries and the latest FICO score are never model inputs.
- A model that scores loans issued in month *t* is trained on loans issued in or before *t* − 17. The 17 months are the embargo: a 12-month label needs 12 months plus 5 months to charge-off before it can be observed. The loop asserts this at every refit.
- Imputation, scaling, category encoding, the typo vocabulary and the reduction of the embeddings to principal components are fitted on training loans only.
- Model settings are fixed in the configuration cell. The number of trees is chosen by early stopping on a held-out fifth of the training loans. No choice uses a test loan.
- Date stamps inside descriptions are removed before any feature is built.

**Models.** A logistic scorecard as the baseline and gradient boosting (`HistGradientBoostingClassifier`), each fitted on the credit file alone, with the word lists, with the embeddings, and with both. Naive benchmarks: FICO rank and the market portfolio.

**Two readings of the text.**
- *Word lists* built from psychological constructs, each with a sign predicted before looking at outcomes. They are transparent on purpose: every feature can be read, challenged and reported as a reason for a decision.
- *Embeddings* from a pretrained language model (`all-MiniLM-L6-v2`), reduced to 16 principal components. The model is used exactly as released and needs no key, account or GPU. Four extra specifications ask what this reading adds in each model: to the credit file alone, and on top of the word lists. Set `USE_EMBEDDINGS = False` to leave it out; if the model cannot be loaded, the notebook says so and continues without it.

**Fixed before the results, and added after.** The word lists, the predicted signs, the model settings, the 20% rule and the model used for the robustness tables (gradient boosting with text) were fixed before the first run on the real data. Three things were added after that run and change none of its numbers: the two scorecard specifications with embeddings (the first run had tested the embeddings in gradient boosting only), the scorecard column of the selection-share table, and the scorecard line of the AUC chart.

**Economic value.** Within each issue month and LendingClub grade, fund the safest 20% of loans according to each model. Selecting within grade gives every portfolio the market's grade mix. Returns are internal rates of return on reconstructed cash flows, net of the 1% service fee. Loans are bought and held, so there is no turnover. The standard deviation of the monthly IRR gap and its worst month stand in for volatility and drawdown.

**Cash-flow reconstruction.** The file gives totals per loan and the month of the last payment, with no payment history. The notebook assumes scheduled instalments until the month before the last payment, the remainder of the cash received in the last-payment month, recoveries net of collection fees nine months later, and remaining principal at par for loans still running at the snapshot.

## Assumptions and limitations

- **Selection.** Descriptions were optional, and the data hold approved loans only. Results describe borrowers who chose to write and whom LendingClub accepted.
- **Period.** Descriptions end in March 2014 and were getting shorter by then (a median of 27 words in 2012 and 14 in early 2014). The test period, December 2011 to March 2014, is short and covers a benign credit environment.
- **Origination values.** Credit attributes in the file are treated as measured at origination.
- **Lexicons.** The word lists are short, hand-built and unvalidated against human coding. They were fixed before the first run on the real data and have not been edited since.
- **Inference.** Standard errors in the in-sample logit are not clustered by issue month. The bootstrap for the return gap treats issue months as independent. Neighbouring months share the same economic conditions, so those intervals are probably too narrow.
- **Library version.** The scorecard's results are identical under scikit-learn 1.6 and 1.9. Gradient boosting's differ slightly between the two: its AUC moves in the third decimal, and the return gain from the text is 25 basis points under 1.6 and 18 under 1.9. The first cell prints the versions of the run.
- **Returns.** Cash-flow timing is reconstructed, so IRRs are approximations. Comparisons between portfolios are more reliable than levels.
- **Payment dates.** The label relies on `last_pymnt_d` marking the last regular payment. Section 2 prints a diagnostic comparing it with the instalments actually paid.
- **Embeddings.** The principal components cannot be read one by one, unlike the word lists. The embedding model was trained years after these loans were made, on general text: it has never seen their outcomes. A lender in 2012, however, had no such model.
- **Polished text.** The requests were written before writing assistants existed. A borrower today can ask a language model to tidy a request, which could remove features such as typing care. This version does not test that; the manuscript discusses it under implementation risks.

## Dry run with mock data

`tests/make_synthetic_lc.py` writes a simulated file with LendingClub's layout and a planted text signal, so the pipeline can be exercised without the download:

```
python tests/make_synthetic_lc.py data/mock/accepted_2007_to_2018Q4.csv.gz --n 150000
LC_DATA_PATH=data/mock/accepted_2007_to_2018Q4.csv.gz  jupyter nbconvert --to notebook --execute lendingclub_text_capstone.ipynb
```

Any path containing `mock` switches the output folder to `outputs_mock` and stamps every figure "MOCK DATA". Mock results are simulated and must never be reported.

## Status

The executed notebook in this repository shows the outputs of the reported run in Google Colab, and its first cell prints the library versions of that run. A first version of the notebook ran on the same data on 6 December 2026 (Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, matplotlib 3.10.0). The two scorecard specifications with embeddings were added after that run and change none of its numbers.

The code was also run outside Colab under newer libraries (pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2). The scorecard's results were identical there. Gradient boosting's differed slightly, as the limitations above describe.

## References

- Berg, Burg, Gombović and Puri (2020), "On the Rise of FinTechs: Credit Scoring Using Digital Footprints", *Review of Financial Studies* 33(7), 2845–2897.
- Iyer, Khwaja, Luttmer and Shue (2016), "Screening Peers Softly: Inferring the Quality of Small Borrowers", *Management Science* 62(6), 1554–1577.
- Meier and Sprenger (2010), "Present-Biased Preferences and Credit Card Borrowing", *American Economic Journal: Applied Economics* 2(1), 193–210.
- Netzer, Lemaire and Herzenstein (2019), "When Words Sweat: Identifying Signals for Loan Default in the Text of Loan Applications", *Journal of Marketing Research* 56(6), 960–980.
- Reimers and Gurevych (2019), "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992; model card `sentence-transformers/all-MiniLM-L6-v2` on Hugging Face.
- Sanz-Guerrero and Arroyo (2025), "Credit Risk Meets Large Language Models: Building a Risk Indicator from Loan Descriptions in P2P Lending", *Inteligencia Artificial* 28(75), 220–247.
- Trope and Liberman (2010), "Construal-Level Theory of Psychological Distance", *Psychological Review* 117(2), 440–463.
- LendingClub prospectus for Member Payment Dependent Notes, 2012 (service charge of 1.00% of payments), SEC EDGAR, CIK 1409970.
- LendingClub, "Collection of Monthly Payments" (default status at 121 days past due; charge-off no later than 150 days past due).

## Use of generative AI

The code in this repository was written and tested with Claude (Anthropic) from the author's prompts, and run by the author in Google Colab. The full acknowledgement is in the manuscript.

The pretrained embedding model of section 4.3 is part of the method and is described in the manuscript under Data and Methodology.
