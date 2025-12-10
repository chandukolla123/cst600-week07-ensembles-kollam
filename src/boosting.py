from sklearn.ensemble import GradientBoostingClassifier

def build_boosting(random_state=42):
    return GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=random_state
    )
