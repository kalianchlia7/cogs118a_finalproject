# Classifier Robustness in Cybersecurity

**Do the "best" machine learning classifiers stay the best when an attacker is trying to fool them?**

This project reproduces Caruana & Niculescu-Mizil's (2006) empirical comparison of supervised learning algorithms on cybersecurity data, then extends it with an evasion attack on phishing detection and a new defense algorithm, the **Trust-Weighted Forest**.

*COGS 118A final project · Kali Anchlia*

---

## Key findings

| | Result |
|---|---|
| **Classifier ranking** | Random forest and gradient boosting ranked best overall, consistent with Caruana & Niculescu-Mizil. KNN ranked lowest overall but was competitive on NSL-KDD. |
| **Training size** | Test accuracy improved with more training data for most classifiers; gains were smallest on NSL-KDD, where accuracy was already above 97%. |
| **Attack** | Faking just 1–5 phishing features dropped every classifier below 50% detection. The most accurate classifier (boosting) was among the easiest to fool; the least accurate (KNN) was the most robust. |
| **Defense** | At w = 0.25, the Trust-Weighted Forest raised average detection under attack from **14.7% → 68.7%**, at a cost of only **2.4 points** of clean accuracy (95.2% → 92.8%). |

---

## Research questions

1. Do Caruana & Niculescu-Mizil's classifier rankings hold on cybersecurity datasets and a non-security control dataset?
2. How does test accuracy change as the amount of training data increases (20%, 50%, 80%)?
3. How robust is each classifier when an attacker manipulates the phishing features they control?
4. Does a random forest that prioritizes hard-to-fake features (a) detect more disguised phishing sites under attack and (b) keep similar accuracy when there is no attack?

---

## Datasets

| Dataset | Domain | Rows* | Features* | % positive | Source |
|---|---|---|---|---|---|
| Phishing Websites | Web security | 5,849 | 30 | 48.4 | [UCI](https://archive.ics.uci.edu/dataset/327/phishing+websites) |
| Spambase | Email security | 4,210 | 57 | 39.9 | [UCI](https://archive.ics.uci.edu/dataset/94/spambase) |
| NSL-KDD | Network intrusion | 15,000 | 115 | 46.5 | [GitHub mirror](https://github.com/jmnwong/NSL-KDD-Dataset) |
| Communities & Crime | Criminology (control) | 1,994 | 100 | 49.8 | [UCI](https://archive.ics.uci.edu/dataset/183/communities+and+crime) |

\*After cleaning. Label convention: `1` = the "bad" class (phishing, spam, attack, high violent crime).

**Cleaning highlights**
- **Duplicates:** 47% of the UCI Phishing dataset (5,206 rows) and 8.5% of Spambase (391 rows) were exact duplicates, which would leak between training and test sets. They were removed.
- **Communities & Crime:** dropped 5 identifier columns and 22 columns that were more than 50% missing; the violent-crime rate was split at the median into high (1) / low (0).
- **NSL-KDD:** one-hot encoded the 3 text features, collapsed 22 attack types into "attack", and took a stratified 15,000-row sample. The official UNB download is no longer available, so the data comes from a GitHub mirror whose 125,973 training rows match the documented size.

---

## Methods

### Classifier comparison
Six classifiers, each wrapped in a scikit-learn pipeline (median imputation → standardization → classifier) so preprocessing is fit on training data only:

| Classifier | Hyperparameters searched |
|---|---|
| Logistic regression | C ∈ {10⁻⁴, …, 10⁴} |
| KNN | k ∈ {1, 3, …, 51}; weights ∈ {uniform, distance} |
| SVM (RBF) | C ∈ {0.01, …, 1000}; γ ∈ {0.001, 0.01, 0.1, 1} |
| Random forest (500 trees) | max features ∈ {1, 2, 4, 8, 16, √d} |
| Gradient boosting | rounds ∈ {100, 300}; learning rate ∈ {0.01, 0.1, 0.3}; max depth ∈ {2, 4, 6} |
| Neural network (MLP) | layers ∈ {(64), (128, 64), (256, 128, 64)}; α ∈ {10⁻⁴, 10⁻³, 10⁻²} |

**Protocol:** 3 train/test partitions (20/80, 50/50, 80/20) × 3 trials (seeds 0–2), stratified splits, hyperparameters chosen by 5-fold stratified cross-validation on the training portion only. **6 classifiers × 4 datasets × 3 partitions × 3 trials = 216 runs.**

### Evasion attack
The 30 Phishing features are split into **21 attacker-controllable** features (properties of the attacker's own URL and page) and **9 hard-to-fake** features (domain age, web traffic, page rank, SSL certificate status, and others that depend on time or third parties). The attacker fakes controllable features one at a time, most revealing first, setting each to the value most common among legitimate sites. Both the order and the values are learned from training data only.

A sensitivity run treating `SSLfinal_State` as controllable is also included (`*_ssl_controllable` files).

### Trust-Weighted Forest
A random forest variant ([`trust_forest.py`](trust_forest.py)) that builds each of its 300 trees from 10 features sampled with **unequal odds**: hard-to-fake features get weight 1, controllable features get weight **w**.

- **w = 1** → equal odds, similar to a standard random forest
- **w = 0** → controllable features are never used

It combines weighted feature sampling from enriched random forests (Amaratunga et al., 2008) with the idea of relying on features attackers cannot change (Tong et al., 2019). What's new is setting the weights by how hard each feature is to fake, with a tunable dial between accuracy and robustness.

```python
from trust_forest import TrustWeightedForest

model = TrustWeightedForest(untrusted_features=CONTROLLABLE, untrusted_weight=0.25)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

---

## Results

### Classifier comparison
| Rankings | Training size |
|---|---|
| ![Rank heatmap](figures/fig1_rank_heatmap.png) | ![Accuracy vs training size](figures/fig2_accuracy_vs_training_size.png) |

### Attack and defense
| Detection under attack | Trust-Weighted Forest |
|---|---|
| ![Attack](figures/fig5_attack_detection.png) | ![Defense](figures/fig6_defense_detection.png) |

![Accuracy vs robustness trade-off](figures/fig7_tradeoff.png)

| Model | Clean accuracy | Avg. detection under attack | Features to drop detection below 50% |
|---|---|---|---|
| Random forest | 95.2% | 14.7% | 3 |
| TWF (w = 1.0) | 94.8% | 11.6% | 2 |
| TWF (w = 0.5) | 94.2% | 26.8% | 4 |
| **TWF (w = 0.25)** | **92.8%** | **68.7%** | **never** |
| TWF (w = 0.1) | 90.5% | 83.4% | never |
| TWF (w = 0.0) | 87.4% | 88.2% | never |

---

## Repository structure

```
├── 01_load_data.ipynb      # Step 1: load, check and clean the 4 datasets
├── run_experiments.py      # Steps 2–3: pipeline, grid search CV, all 216 runs
├── 02_results.ipynb        # Step 4: tables and Figures 1–4
├── 03_attack.ipynb         # Steps 5–6: evasion attack + Trust-Weighted Forest evaluation
├── trust_forest.py         # The Trust-Weighted Forest algorithm
├── results/                # results.csv, per-run CV tables, attack and defense summaries
├── figures/                # all report figures
└── data/                   # raw and cleaned data (not tracked; see below)
```

---

## Reproducing the results

**1. Set up the environment** (Python 3.10+; developed on Python 3.14):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter
```

**2. Download the data** into `data/raw/`:
```bash
mkdir -p data/raw data/clean && cd data/raw
curl -L "https://archive.ics.uci.edu/static/public/94/spambase.zip" -o spambase.zip
curl -L "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip" -o phishing.zip
curl -L "https://archive.ics.uci.edu/static/public/183/communities+and+crime.zip" -o communities.zip
unzip -o spambase.zip && unzip -o phishing.zip && unzip -o communities.zip
curl -L "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt" -o "KDDTrain+.txt"
rm *.zip && cd ../..
```

**3. Run in order:**

| Step | Command / file | Time |
|---|---|---|
| Clean data | Run all cells in `01_load_data.ipynb` | < 1 min |
| Main experiment | `caffeinate -i python run_experiments.py` (`caffeinate` keeps a Mac awake; omit on other systems) | ~15–20 min |
| Figures | Run all cells in `02_results.ipynb` | < 1 min |
| Attack + defense | Run all cells in `03_attack.ipynb` | ~3 min |

`run_experiments.py` saves after every run and skips completed runs, so it can be stopped and restarted. To run a subset: `python run_experiments.py spambase phishing`.

---

## Limitations

- The Trust-Weighted Forest is evaluated under the same threat model that defines it (the attacker only changes controllable features), so its gains are a best case.
- The controllable / hard-to-fake split is a judgment call, as the `SSLfinal_State` sensitivity check shows.
- The attack was tested on one dataset, all experiments use accuracy as the only metric, and hyperparameter grids were reduced from the original study.

---

## References

1. Amaratunga, D., Cabrera, J., & Lee, Y.-S. (2008). Enriched random forests. *Bioinformatics*, 24(18), 2010–2014.
2. Biggio, B., & Roli, F. (2018). Wild patterns: Ten years after the rise of adversarial machine learning. *Pattern Recognition*, 84, 317–331.
3. Caruana, R., & Niculescu-Mizil, A. (2006). An empirical comparison of supervised learning algorithms. *ICML*, 161–168.
4. Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999). *Spambase* [Dataset]. UCI Machine Learning Repository.
5. Mohammad, R. M., Thabtah, F., & McCluskey, L. (2012). An assessment of features related to phishing websites using an automated technique. *ICITST*, 492–497.
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
7. Redmond, M. (2002). *Communities and Crime* [Dataset]. UCI Machine Learning Repository.
8. Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data set. *IEEE CISDA*, 1–6.
9. Tong, L., Li, B., Hajaj, C., Xiao, C., Zhang, N., & Vorobeychik, Y. (2019). Improving robustness of ML classifiers against realizable evasion attacks using conserved features. *USENIX Security*, 285–302.

---

## AI usage

Claude (Anthropic) was used to write this README. Other AI usage (along with additional project detail) is outlined in the formal report for this project (contact owner/author to view). 
