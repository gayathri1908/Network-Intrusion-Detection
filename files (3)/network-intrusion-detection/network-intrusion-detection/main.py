"""Network Intrusion Detection using Random Forest on the NSL-KDD dataset."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
DATA_DIR = Path(__file__).parent / "data"

COLUMNS = """duration protocol_type service flag src_bytes dst_bytes land
wrong_fragment urgent hot num_failed_logins logged_in num_compromised root_shell
su_attempted num_root num_file_creations num_shells num_access_files
num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate
srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate
srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate
dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate
dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate
dst_host_srv_rerror_rate label difficulty""".split()

CATEGORICAL = ["protocol_type", "service", "flag"]


def load_data(filename):
    """Read a dataset file, downloading it on the first run."""
    path = DATA_DIR / filename
    if not path.exists():
        print(f"Downloading {filename} ...")
        DATA_DIR.mkdir(exist_ok=True)
        df = pd.read_csv(BASE_URL + filename, names=COLUMNS)
        df.to_csv(path, index=False, header=False)
    return pd.read_csv(path, names=COLUMNS)


def clean(df):
    """Remove missing and duplicate rows, then create X and y (0 = normal, 1 = attack)."""
    df = df.dropna().drop(columns="difficulty").drop_duplicates()
    y = (df["label"] != "normal").astype(int)
    X = df.drop(columns="label")
    return X, y


def evaluate(title, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"\n--- {title} ---")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred):.4f}")
    print(f"Correct normal: {tn} | False alarms: {fp}")
    print(f"Missed attacks: {fn} | Detected attacks: {tp}")


def main():
    # 1-2. Load and clean
    X, y = clean(load_data("KDDTrain+.txt"))
    X_new, y_new = clean(load_data("KDDTest+.txt"))

    # 3. Convert text columns into numbers (one-hot encoding)
    X = pd.get_dummies(X, columns=CATEGORICAL)
    X_new = pd.get_dummies(X_new, columns=CATEGORICAL)
    X_new = X_new.reindex(columns=X.columns, fill_value=0)

    # 4. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Train
    print("Training Random Forest ...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 6. Evaluate
    evaluate("Test split (20% of KDDTrain+)", y_test, model.predict(X_test))
    evaluate("Unseen data (KDDTest+, has new attack types)",
             y_new, model.predict(X_new))

    # 7. Predict individual connections
    sample = X_new.sample(5, random_state=1)
    print("\n--- Sample predictions ---")
    for prediction, actual in zip(model.predict(sample), y_new.loc[sample.index]):
        names = {0: "Normal", 1: "Attack"}
        print(f"Predicted: {names[prediction]:<7} Actual: {names[actual]}")


if __name__ == "__main__":
    main()
