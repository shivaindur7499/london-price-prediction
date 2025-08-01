import pickle
from joblib import dump
import sklearn

print("✅ scikit-learn version:", sklearn.__version__)

with open("knn_model.pkl", "rb") as f:
    model = pickle.load(f)

dump(model, "knn_model.joblib")
print("✅ Saved as knn_model.joblib")