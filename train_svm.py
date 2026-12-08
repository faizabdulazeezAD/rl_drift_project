import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


#LOAD NORMAL DATA
normal_df = pd.read_csv("data/agent_transitions_with_delta.csv")

# convert strings to lists
normal_df["o_t"] = normal_df["o_t"].apply(eval)
normal_df["delta_o"] = normal_df["delta_o"].apply(eval)

# label = 0 (normal)
normal_df["label"] = 0

#LOAD DRIFTED DATA
drift_df = pd.read_csv("data/drift_transitions_with_delta.csv")

drift_df["o_t"] = drift_df["o_t"].apply(eval)
drift_df["delta_o"] = drift_df["delta_o"].apply(eval)

# label = 1 (drift)
drift_df["label"] = 1


#COMBINE DATA SETS
df = pd.concat([normal_df, drift_df], ignore_index=True)

# BUILD FEATURE VECTOR....... (o_t, a_t, delta_o)
X = []

for _, row in df.iterrows():

    features = (
        row["o_t"]
        + [row["a_t"]]
        + row["delta_o"]
    )

    X.append(features)

X = np.array(X)

y = df["label"].values

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# TRAIN SVM CLASSIFIER
model = SVC(kernel="rbf")

model.fit(X_train, y_train)

# TO PREDICT AND EVALUATE

y_pred = model.predict(X_test)
# fOR EVALUATION, I AM USING THE CLASSIFICATION REPORT, CONFUSION MATRIX, AND ACCURACY SCORE.
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))