# RiskEval: does your model really generalise?
 
End-of-year project (third-year Applied Mathematics, Faculty of Sciences of Tunis). Work in progress.
 
RiskEval asks whether a model's reported performance is reliable, or whether it mostly depends on how it was measured. Credit risk is its first case study. The goal is a Python library for this kind of evaluation.
 
> **In short:** on US small business loans, the AUC of a gradient boosting model is 0.720 under random cross-validation (1999-2009 loans) and 0.587 on future loans (2010-2019). Confidence intervals clustered by current loan holder are about 4 to 6 times wider than intervals clustered by borrower.
 
## Main result
 
A bank wants to predict, **on the day it grants a loan**, whether it will be repaid. A good score measured on past data does not guarantee a good score on new loans.
 
| Evaluation (AUC) | Logistic regression | Gradient boosting |
|---|---|---|
| A. Standard cross-validation (random shuffle) | 0.646 | 0.720 |
| B. Grouped by current loan holder | 0.622 | 0.682 |
| E. Grouped by borrower | 0.646 | 0.720 |
| C. Future loans (2010-2019) | **0.524** | **0.587** |
 
- The largest drop appears on future loans.
- Grouping by borrower has no visible effect.
- On future loans, the models predict 28.2% (logistic) and 25.8% (boosting) defaults, against 7.9% observed.
 
The cause of the temporal drop has not been isolated yet.
 
## Uncertainty: the choice of cluster matters
 
95% confidence intervals on future loans (bootstrap, 200 resamples):
 
| AUC | By loan | By borrower | By current holder |
|---|---|---|---|
| Logistic | [0.521, 0.527] | [0.520, 0.527] | [0.506, 0.540] |
| Boosting | [0.584, 0.590] | [0.584, 0.590] | [0.572, 0.600] |
| Difference (boosting - logistic) | [0.060, 0.067] | [0.060, 0.067] | [0.050, 0.080] |
 
The advantage of boosting stays positive in all three cases. The current holder is not necessarily the originating bank, so the last column is a sensitivity analysis.
 
## Two problematic variables
 
**Loan term (`TermInMonths`)** appears to be modified after default:
 
- 82.0% of repaid loans have a term that is a multiple of 12 months, against 8.9% of defaults;
- used alone, it reaches an AUC of 0.780;
- none of the 15 other variables tested exceeds 0.638.
 
**Bank state (`BankState`)** very likely describes the bank the loan is assigned to today. The SBA data dictionary defines the bank this way.
 
Both variables are excluded from the models. Removing `BankState` clearly reduced the gap between evaluations A and B (from 0.065 to 0.024 for logistic regression).
 
## Data
 
Small business loans guaranteed by the US Small Business Administration **7(a)** programme, published on [data.sba.gov](https://data.sba.gov) ("7(a) & 504 FOIA" dataset, public domain).
 
| | Training (1999-2009) | Test (2010-2019) |
|---|---|---|
| Number of loans | 615,140 | 421,921 |
| Default rate | 23.6% | 7.9% |
 
Of 1,236,084 raw loans, 1,037,061 have a known outcome: paid in full (`P I F`) or charged off (`CHGOFF`). The data is not included in the repository.
 
## Repository layout
 
| Path | Content |
|---|---|
| `notebooks/01_exploration.ipynb` | Data, target, temporal split, censoring |
| `notebooks/02_fuites.ipynb` | Leakage search |
| `notebooks/03_modeles.ipynb` | Models, evaluations, bootstrap |
| `notebooks/04_verification_banque.ipynb` | Lender identifier check |
| `scripts/prepare_sba.py` | Data preparation |
| `src/riskeval/` | Library (only the classification metrics are written so far) |
| `tests/` | Metric tests |
| `docs/specification.md` | Project specification |
 
Notebooks and specification are written in French.
 
## Reproducing the results
 
1. Install the dependencies:
 
   ```bash
   pip install -r requirements.txt jupyter
   ```
 
2. Download the `FOIA_7a_FY*.csv` files into a `Desktop/DATASETS` folder in your home directory.
 
3. Prepare the data:
 
   ```bash
   python scripts/prepare_sba.py --dossier <path to DATASETS>
   ```
 
4. Create `statuts.csv.gz` with the script in section 7 of notebook 01, adapting the path.
 
5. Run the notebooks in order.
 
To run the tests:
 
```bash
pip install -e ".[dev]"
pytest
```
 
## Limitations
 
- The target is **provisional**: ongoing loans are discarded, which introduces bias, especially for recent years (25.8% of loans still ongoing in 2019).
- The originating bank is not identified in the data used.
- The borrower identifier is approximate (name and address).
- The leakage test examines variables one at a time.
- The bootstrap only measures test-set uncertainty: the models stay fixed.
- The actual coverage of the intervals has not yet been checked by simulation.
 
## Next steps
 
1. Move to a fixed-horizon target (default within 60 months).
2. Study calibration and the 2010-2014 period, where censoring is low.
3. Turn the clustered bootstrap into a reusable, tested function.
4. Check interval coverage by simulation.
 
## Glossary
 
| Term | Meaning |
|---|---|
| **Default** | The borrower does not repay and the lender records a loss |
| **Variable** | A piece of information about a loan used by the model (amount, sector…) |
| **Training / test** | Data used to learn, then new data used to check |
| **Cross-validation** | Splitting data into several parts, each used once as the test set |
| **Grouped validation** | All loans of a group stay on the same side of the split |
| **AUC** | Ability to rank risks: 0.5 is chance, 1 is a perfect ranking |
| **Data leakage** | Information not available at the actual time of the decision |
| **Censoring** | The final outcome is not yet known (ongoing loan) |
| **Bootstrap** | Repeated resampling to measure uncertainty |
| **Confidence interval** | Range of values reflecting the uncertainty of an estimate |
 
---