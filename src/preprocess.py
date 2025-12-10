from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

def make_preprocess_pipeline(scale=False):
    if scale:
        return Pipeline([
            ("scaler", StandardScaler())
        ])

    # Safe passthrough transformer
    return FunctionTransformer(lambda x: x)
