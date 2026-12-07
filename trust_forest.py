"""
Trust-Weighted Forest: a random forest variant whose trees are built mostly
from features an attacker cannot easily fake.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier


