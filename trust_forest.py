"""
Trust-Weighted Forest: a random forest variant whose trees are built mostly
from features an attacker cannot easily fake.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier

class TrustWeightedForest(BaseEstimator, ClassifierMixin):
    def __init__(self, untrusted_features=(), untrusted_weight=0.25,
                 n_trees=300, features_per_tree=10, random_state=0):

        # untrusted_features : names of the easy to fake fetures
        # untrusted_weight : the dial w: how likely easyto fake features are to be picked
        #   (hardtofake features always get weight 1)
        # n_trees : how many trees vote
        # features_per_tree : how many feature each tree gets to see
        # random_state : reproducible randomness
        self.untrusted_features = untrusted_features
        self.untrusted_weight = untrusted_weight
        self.n_trees = n_trees
        self.features_per_tree = features_per_tree
        self.random_state = random_state

    def fit(self, X, y): #training, builds all trees
        names = list(X.columns) #featur names
        X=np.asarray(X) #dataframe, plain nump array
        y=np.asarray(y)
        n_rows, n_features = X.shape

        weights = np.array([self.untrusted_weight if name in self.untrusted_features 
                            else 1.0 for name in names])

        #one weight per feature... w for easy to fake, 1 for hard to fake

        self.feature_probs_ = weights / weights.sum()
        m = min(self.features_per_tree, int((weights > 0).sum()))

        rng = np.random.default_rng(self.random_state) #random number generator=rng
        self.classes_ = np.unique(y)
        self.trees_ = []
        self.tree_features_ = []
        #the _ underscore is the sklearn convention for 'learned during fit'

        for i in range(self.n_trees):
            features = rng.choice(n_features, size=m, replace=False, p=self.feature_probs_)
                # THE KEY line: pick m features using the trust probabilities
                # replace=False ==no feature picked twice for the same tree
            rows = rng.integers(0, n_rows, size=n_rows)
            #boostrap sample, n random row numbers w/repeats allowed
            #everytree sees a slightly diff. version of the data

            tree = DecisionTreeClassifier(random_state=int(rng.integers(1_000_000)))
            tree.fit(X[rows][:, features], y[rows])
                #train this tree on its rows + only its chosen features
            self.trees_.append(tree)
            self.tree_features_.append(features)
                #need to remember which features each tree used
        return self


    def predict_proba(self, X):
        #each tree votes , ave. votes into prob/class
        X=np.asarray(X)
        votes = np.zeros((X.shape[0], len(self.classes_)))  

        for tree, features in zip(self.trees_, self.tree_features_):
            tree_probs = tree.predict_proba(X[:, features])

            for j, cls in enumerate(tree.classes_):
                votes[:, np.searchsorted(self.classes_, cls)] += tree_probs[:, j]

        return votes / len(self.trees_) #ave. over trees, probability of phishing/legit

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
            #pick the class with the most votes        
    
    
    