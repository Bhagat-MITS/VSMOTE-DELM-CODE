import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from delm_model import DELM

def evaluate_performance(y_true, y_pred, y_prob):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc_roc': roc_auc_score(y_true, y_prob)
    }

def vsmote_delm_pipeline(X, y, smote_variants, k=5, random_state=42, delm_params=None, threshold=0.5):
    """
    Pipeline for running V-SMOTE-DELM hybrid classification with k-fold CV.
    """
    if delm_params is None:
        delm_params = {}
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    results = []
    for smote in smote_variants:
        metrics_list = []
        for train_idx, test_idx in skf.split(X_scaled, y_enc):
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y_enc[train_idx], y_enc[test_idx]
            X_res, y_res = smote.fit_resample(X_train, y_train)
            model = DELM(input_dim=X_res.shape[1], **delm_params)
            model.fit(X_res, y_res)
            y_prob = model.predict(X_test)
            y_pred = (y_prob > threshold).astype(int)
            metrics = evaluate_performance(y_test, y_pred, y_prob)
            metrics_list.append(metrics)
        avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0]}
        results.append({'smote': smote.__class__.__name__, 'metrics': avg_metrics})
    return results