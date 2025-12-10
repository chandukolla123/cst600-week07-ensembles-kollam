from sklearn.tree import DecisionTreeClassifier

def build_base_tree(random_state=42):
    return DecisionTreeClassifier(
        max_depth=None,
        random_state=random_state
    )
