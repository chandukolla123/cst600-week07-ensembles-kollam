from sklearn.ensemble import BaggingClassifier
from base_tree import build_base_tree

def build_bagging(random_state=42):
    return BaggingClassifier(
        estimator=build_base_tree(random_state),
        n_estimators=50,
        bootstrap=True,
        oob_score=True,
        random_state=random_state
    )
