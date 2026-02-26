import joblib
import pandas as pd
import numpy as np
from scipy.io import loadmat
import json
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

def prep_df(data_dict):
    """Preserves all interconnected features (Pitch, Jitter, Slopes, Formants)"""
    # Filter out metadata keys
    cols = [k for k in data_dict.keys() if not k.startswith('__') and k not in ['subject_id', 'filename']]
    
    df_dict = {k: data_dict[k].flatten() for k in cols}
    df = pd.DataFrame(df_dict).fillna(0)
    
    X = df.drop(columns=['label'])
    y = df['label'].astype(int)
    return X, y, list(X.columns)

def main():
    print("--- Phase 1: Data Assembly ---")
    try:
        # Loading your specific ASD/TD split data
        train_data = loadmat('train_data.mat')
        val_data = loadmat('val_data.mat')
        
        X_train, y_train, feat_names = prep_df(train_data)
        X_val, y_val, _ = prep_df(val_data)
        
        print(f"Dataset Ready: {len(feat_names)} interconnected features per sample.")
    except Exception as e:
        print(f"Error: {e}. (Ensure your extraction script finished successfully first).")
        return

    print("\n--- Phase 2: Feature Intelligence ---")
    # Feature Selection:ANOVA F-test to pick the most discriminative vocal markers
    k_best = min(30, len(feat_names))
    selector = SelectKBest(score_func=f_classif, k=k_best)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_val_sel = selector.transform(X_val)
    
    selected_features = [feat_names[i] for i in selector.get_support(indices=True)]
    print(f"Selected Top Markers: {selected_features[:5]}...")

    # Scaling: Z-score normalization for disparate units (Hz vs ratios)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_val_scaled = scaler.transform(X_val_sel)

    print("\n--- Phase 3: Ensemble Construction ---")
    # 1. Random Forest: Captures non-linear prosodic rhythm
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
    
    # 2. SVM: Finds the optimal hyper-plane for high-dimensional acoustic data
    svm_base = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    svm = CalibratedClassifierCV(svm_base, method='sigmoid', cv=3)
    
    # 3. Gradient Boosting: Corrects errors in edge-case vocalizations
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)

    # Soft Voting Ensemble: The final "consensus" model
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('svm', svm), ('gb', gb)],
        voting='soft',
        weights=[1.2, 1.0, 0.8] 
    )

    ensemble.fit(X_train_scaled, y_train)

    print("\n--- Phase 4: Final Validation Results ---")
    y_pred = ensemble.predict(X_val_scaled)
    print(classification_report(y_val, y_pred, target_names=['TD (Typical)', 'ASD']))

    # SAVE BUNDLE: Freezing the model for your manual test use
    bundle = {
        'model': ensemble,
        'scaler': scaler,
        'selector': selector,
        'feature_names': feat_names,
        'selected_features': selected_features
    }
    joblib.dump(bundle, 'asd_model_bundle.joblib')
    print("\nSUCCESS: 'asd_model_bundle.joblib' generated.")
    print("You can now run your manual test script on any specific file.")

if __name__ == "__main__":
    main()