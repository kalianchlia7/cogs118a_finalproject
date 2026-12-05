#runs the full split, grid search, test, for one classifier on one dataset
#the experiment function

import time     
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import json #to save hyperparameters in a redable format
import sys #for reading dataset names typed in terminal

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=UserWarning)

CLEAN = Path("data/clean") #cleaned CSVs
RESULTS = Path("results") #where the results will be saved
RESULTS.mkdir(exist_ok=True) #making the folder is it isn't there

TRAIN_FRACTIONS = [0.2, 0.5, 0.8]   # the 3 partitions 20%, 50%, 80% of data used for training
N_TRIALS = 3                        #repeat each partition 3x w/ different random splits
CV_FOLDS = 5                        # cross validation in training


#classifiers in dicitonary with the grid of hyperparameters to try

CLASSIFIERS = {

    #logreg draws a straight boundary bw/ the two classes
    "logreg": (
        LogisticRegression(max_iter=5000), #max_iter is how many steps it gets to converge, 5000 so it doesn't stop early
        {"clf__C": np.logspace(-4, 4, 9)}, #pipeline is named clf
        #small C keeps the model simple, which can underfit while big C fits the training data tightly, which can overfit
        #try to keep range appropriate w / logspace
    ),

    #knnlabels a point by majority vote of its k closest training points
    "knn": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": list(range(1, 52, 2)), # k → how many nearest neighbors vote
         "clf__weights": ["uniform", "distance"]}, # uniform: every neighbor's vote counts equally, distance: closer neighbors count more
    ),

    #svm finds the widest gap boundary b/w classes, rbf kernel lets it curve
    "svm": (
        SVC(kernel="rbf"), #rbf kernel lets SVM draw curves instead of only straight lines
        {"clf__C": [0.01, 0.1, 1, 10, 100, 1000], # C: same idea as logreg, penalty for misclassifying training points
         "clf__gamma": [0.001, 0.01, 0.1, 1]},
            # gamma: how far one training point influence reaches
            # small = smooth boundary and big = wiggly boundary that couldd overfit
    ),

    # random forest--> 500 trees on random samples of the data, majority vote
    "random_forest": (
        RandomForestClassifier(n_estimators=500, random_state=0), # n_estimators, number of trees, 500
        {"clf__max_features": [1, 2, 4, 8, 16, "sqrt"]},   # max_features... how many features each split gets to look at
            #sqrt of total features is the usual default here
    ),

    #boositng builds small trees one at a time, each fixing the last ones' mistakes
    "boosting": (
        HistGradientBoostingClassifier(early_stopping=False, random_state=0),
        {"clf__max_iter": [100, 300], # max_iter : # of boosting rounds = number of trees
         "clf__learning_rate": [0.01, 0.1, 0.3], # learning_rate : how much each new tree corrects last ones
         #   small = slow and careful, big = fast but can overshoot
         "clf__max_depth": [2, 4, 6]}, # max_depth : how deep each tree can grow, small trees = weak learners
    ),

    "mlp": (
        #mlp is a neural network w/layers of neurons that learn combos of the features
        MLPClassifier(max_iter=500, early_stopping=True, random_state=0),
            # early_stopping=True -> holds out 10% of training data, stops when it stops improving
        {"clf__hidden_layer_sizes": [(64,), (128, 64), (256, 128, 64)],
            # network shape : (64,) = 1 layer of 64 neurons
            # (128, 64) = 2 layers, (256, 128, 64) = 3 laers
         "clf__alpha": [1e-4, 1e-3, 1e-2]}, # alpha : regularization, bigger = simpler network
    ),

}

def load_dataset(name):
    df = pd.read_csv(CLEAN / f"{name}.csv")
    y = df.pop("label") #pull labels out =y, and the rest=features
    return df, y

# bundle preprocessing + classifier into one object that GridSearchCV treats as a single model
#the pipeline only learns from the training data
#bc data can leak if it scales the whole dataset before splitting, dont use test data here
def make_pipeline(model): 
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")), #fill missing cells w/ a median
        ("scale", StandardScaler()), # rescale each feature → mean 0, std 1
        ("clf", model), # the actual classifier, named "clf"
    ])

def run_one(X, y, clf_name, train_frac, trial):
    model, grid = CLASSIFIERS[clf_name]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_frac, stratify=y, random_state=trial
    )

    search = GridSearchCV(
        make_pipeline(model),
        param_grid = grid,
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=trial),
        scoring="accuracy",
        return_train_score=True,
        n_jobs=-1,
    )

    start = time.time()
    search.fit(X_train, y_train)
    seconds = time.time() - start #how long it took

    train_acc = accuracy_score(y_train, search.predict(X_train))
    test_acc = accuracy_score(y_test, search.predict(X_test)) #accuracy on test data its never seen

    #to clean things up a bit
    best_params = {
        k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
        for k, v in search.best_params_.items()
    }

    result = {
        "classifier": clf_name,
        "train_frac": train_frac,
        "trial": trial,
        "train_acc": train_acc,
        "val_acc": search.best_score_,
        "test_acc": test_acc,
        "best_params": best_params,
        "seconds": round(seconds, 1),
    }

    cv_table = pd.DataFrame(search.cv_results_)

    return result, cv_table

# ---------------------------------------------------------------
# Quick test of run_one (kept for reference, replaced by the full loop below)
# Logistic regression on Spambase (4,210 rows after removing duplicates), trial 0:
#   train 20% → train 0.923 | val 0.898 | test 0.917 | best C = 0.1
#   train 50% → train 0.927 | val 0.917 | test 0.927 | best C = 1.0
#   train 80% → train 0.930 | val 0.925 | test 0.922 | best C = 10.0
# → function works: ~92% test accuracy, train ≥ val, best C grows with more data
# ---------------------------------------------------------------
#this is a temporary quick test on logistic regressino on spambase with 1 trial
#if __name__ == "__main__":
#    X, y = load_dataset("spambase")
#    print(f"spambase: {X.shape[0]} rows, {X.shape[1]} features\n")
#
#    for frac in TRAIN_FRACTIONS:
#        result, cv_table = run_one(X, y, "logreg", train_frac=frac, trial=0)
#        print(f"train {int(frac*100)}% | "
#              f"train {result['train_acc']:.3f} | "
#              f"val {result['val_acc']:.3f} | "
#              f"test {result['test_acc']:.3f} | "
#              f"best {result['best_params']} | "
#              f"{result['seconds']}s")


#output setting
DATASETS = ["phishing", "spambase", "communities", "nslkdd"]  # names must match the CSV filenames in data/clean/

RESULTS_FILE = RESULTS / "results.csv" # the main results table --> results/results.csv

CV_DIR = RESULTS / "cv_tables"
CV_DIR.mkdir(exist_ok=True)

#some more helpers for saving and resuming
def already_finished():
    # checks which runs are already finished (dont want a restart redoin them)

    if not RESULTS_FILE.exists():
        return set()
        # set is quick for checking

    done = pd.read_csv(RESULTS_FILE)
    return set(zip(done["dataset"], done["classifier"], done["train_frac"], done["trial"]))
        # each tuple is basically one finished runs ID

def save_result(result, cv_table):

    row = pd.DataFrame([result])
    row["best_params"] = json.dumps(result["best_params"])
    row.to_csv(RESULTS_FILE, mode="a", header=not RESULTS_FILE.exists(), index=False)

    pct = int(result["train_frac"] * 100)
    cv_name = f"{result['dataset']}_{result['classifier']}_{pct}_trial{result['trial']}.csv"
        # ex. spambase_svm_80_trial2.csv : name says exactly which run it was
    cv_table.to_csv(CV_DIR / cv_name, index=False)

#full experiment loop (similar to the testing but actually for all classifers)

if __name__ == "__main__":
    datasets_to_run = sys.argv[1:] or DATASETS
        # sys.argv : list of words typed in the terminal command
        # "or DATASETS": nothing typed after filename =empty list , use all 4

    done = already_finished()

    total = len(datasets_to_run) * len(CLASSIFIERS) * len(TRAIN_FRACTIONS) * N_TRIALS
        # all 4 datasets = 4 × 6 × 3 × 3 = 216
    count = 0
    overall_start = time.time()

    for dataset in datasets_to_run:
        X, y = load_dataset(dataset) #loading once/dataset instead of once/run is better
        print(f"\n=== {dataset}: {X.shape[0]} rows, {X.shape[1]} features ===")


    for classifier_name in CLASSIFIERS:
            for frac in TRAIN_FRACTIONS:
                for trial in range(N_TRIALS):
                    count += 1

                    if (dataset, classifier_name, frac, trial) in done:
                        print(f"[{count}/{total}] skip (already finished): {classifier_name} {int(frac*100)}% trial {trial}")
                        continue

                    result, cv_table = run_one(X, y, classifier_name, frac, trial)
                    result = {"dataset": dataset, **result}
                    save_result(result, cv_table)

                    minutes = (time.time() - overall_start) / 60
                    print(f"[{count}/{total}] {classifier_name:13} {int(frac*100)}% trial {trial} | "
                          f"train {result['train_acc']:.3f} val {result['val_acc']:.3f} "
                          f"test {result['test_acc']:.3f} | {result['seconds']}s | {minutes:.1f} min total")

    print(f"\nfinished. results saved to {RESULTS_FILE}")        

