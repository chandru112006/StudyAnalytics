import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

SUBJECT_COLS = ["Mathematics_Score","Physics_Score","Chemistry_Score",
                "Programming_Score","English_Score","Statistics_Score"]

FEATURE_COLS = [
    "Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate",
    "Participation_Level","Previous_GPA","Project_Score",
    "Mathematics_Score","Physics_Score","Chemistry_Score",
    "Programming_Score","English_Score","Statistics_Score"
]

def preprocess_data(df):
    """Preprocess the student dataset."""
    df = df.copy()
    # Encode categoricals
    le = LabelEncoder()
    for col in ["Gender","Department","Study_Style","Extra_Curricular","Grade","Risk_Level"]:
        if col in df.columns:
            df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
    # Fill missing
    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df

def train_score_predictor(df, model_type="Random Forest"):
    """Train a regression model to predict Final_Score."""
    df_proc = preprocess_data(df)
    avail_feats = [c for c in FEATURE_COLS if c in df_proc.columns]
    if "Final_Score" not in df_proc.columns:
        return None, None, None, None

    X = df_proc[avail_feats]
    y = df_proc["Final_Score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if model_type == "XGBoost" and XGBOOST_AVAILABLE:
        model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1,
                             random_state=42, verbosity=0)
    elif model_type == "Gradient Boosting":
        model = GradientBoostingRegressor(n_estimators=100, max_depth=4,
                                          learning_rate=0.1, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=8,
                                      random_state=42, n_jobs=-1)

    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    metrics = {
        "RMSE": round(rmse, 3),
        "R2_Score": round(r2, 3),
        "MAE": round(np.mean(np.abs(y_test - preds)), 3),
        "Model": model_type,
        "Features": avail_feats,
        "Test_Size": len(y_test),
        "Train_Size": len(y_train),
    }

    # Feature importance
    if hasattr(model, "feature_importances_"):
        fi = pd.DataFrame({
            "Feature": avail_feats,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)
    else:
        fi = None

    return model, scaler, metrics, fi

def train_grade_classifier(df):
    """Train a classifier to predict Grade."""
    df_proc = preprocess_data(df)
    avail_feats = [c for c in FEATURE_COLS if c in df_proc.columns]
    if "Grade" not in df_proc.columns:
        return None, None, None

    le = LabelEncoder()
    y = le.fit_transform(df_proc["Grade"].astype(str))
    X = df_proc[avail_feats]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)
    acc = accuracy_score(y_test, preds)

    return clf, scaler, le, round(acc, 3)

def perform_kmeans_clustering(df, n_clusters=4):
    """Cluster students based on academic performance."""
    cluster_feats = [c for c in [
        "Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate",
        "Participation_Level","Final_Score","Project_Score"
    ] if c in df.columns]

    X = df[cluster_feats].fillna(df[cluster_feats].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df = df.copy()
    df["Cluster"] = labels

    # Label clusters
    cluster_means = df.groupby("Cluster")["Final_Score"].mean().sort_values(ascending=False)
    label_map = {}
    labels_list = ["High Achievers 🏆","Above Average ⭐","Developing Learners 📘","At-Risk Students ⚠️"]
    for rank, (cluster_id, _) in enumerate(cluster_means.items()):
        label_map[cluster_id] = labels_list[rank] if rank < len(labels_list) else f"Cluster {rank}"

    df["Cluster_Label"] = df["Cluster"].map(label_map)
    return df, kmeans, scaler, cluster_feats

def predict_for_student(model, scaler, feature_values, feature_names):
    """Predict final score for a single student."""
    X = pd.DataFrame([feature_values], columns=feature_names)
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]
    return round(float(np.clip(pred, 0, 100)), 1)

def get_elbow_inertia(df, max_k=10):
    """Compute inertia values for elbow plot."""
    cluster_feats = [c for c in [
        "Attendance_Percentage","Study_Hours_Per_Day","Assignment_Completion_Rate",
        "Participation_Level","Final_Score","Project_Score"
    ] if c in df.columns]
    X = df[cluster_feats].fillna(df[cluster_feats].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    inertias = []
    for k in range(2, max_k+1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
    return list(range(2, max_k+1)), inertias
