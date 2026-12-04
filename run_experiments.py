#runs the full split, grid search, test, for one classifier on one dataset
#the experiment function

import time     
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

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