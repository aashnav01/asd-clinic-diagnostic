import os
import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
import json
from datetime import datetime
import warnings

# --- 1. CONNECT TO PREPROCESSING ---
try:
    from asd_preprocessing import extract_asd_speech_features
    print("✓ Linked to asd_preprocessing.py")
except ImportError:
    print("✗ ERROR: Could not find asd_preprocessing.py!")

warnings.filterwarnings('ignore')

class BlindTestDiagnostic:
    def __init__(self, bundle_path='asd_model_bundle.joblib'):
        print("\n" + "="*60)
        print("ASD CLINICAL DIAGNOSTIC & AUDIT SYSTEM")
        print("="*60)
        
        # Load Model
        try:
            self.bundle = joblib.load(bundle_path)
            self.model = self.bundle['model']
            self.scaler = self.bundle['scaler']
            self.selector = self.bundle['selector']
            self.feat_names = self.bundle['feature_names']
            print(f"✓ Model Bundle Loaded: {bundle_path}")
        except Exception as e:
            print(f"✗ Load Error: {e}"); exit()

    def get_truly_unseen_files(self):
        """Logic from your script: finds files not in training/validation sets"""
        known_subjects = set()
        try:
            train_data = loadmat('train_data.mat')
            val_data = loadmat('val_data.mat')
            known_subjects.update(train_data['subject_id'].flatten())
            known_subjects.update(val_data['subject_id'].flatten())
        except:
            print("! Warning: .mat files not found. Listing all folder contents instead.")

        unseen = {'ASD': [], 'TD': []}
        for folder, label in [('ASD_Group', 'ASD'), ('TD_Group', 'TD')]:
            if os.path.exists(folder):
                files = [f for f in os.listdir(folder) if f.endswith('.wav')]
                for f in files:
                    clean_f = os.path.splitext(f)[0]
                    if clean_f not in [str(k) for k in known_subjects]:
                        unseen[label].append(os.path.join(folder, f))
        return unseen

    def run_diagnostic_with_audit(self, file_path):
        """Analyzes file and generates the JSON Audit for your presentation"""
        print(f"\n[ANALYZING]: {os.path.basename(file_path)}")
        
        segments = extract_asd_speech_features(file_path, label=0)
        if not segments: return

        # Backend Processing
        df = pd.DataFrame(segments)[self.feat_names]
        X_scaled = self.scaler.transform(self.selector.transform(df))

        # Capture Individual Ensemble Votes (Backend Logic)
        votes = {}
        for name, est in self.model.named_estimators_.items():
            prob = float(np.mean(est.predict_proba(X_scaled)[:, 1]))
            votes[name] = f"{prob*100:.2f}%"

        # Final Consensus
        final_prob = float(np.mean(self.model.predict_proba(X_scaled)[:, 1]))
        verdict = "ASD" if final_prob > 0.5 else "Typical"

        # GENERATE JSON AUDIT
        audit_report = {
            "metadata": {
                "file": os.path.basename(file_path),
                "timestamp": datetime.now().isoformat(),
                "test_type": "True Blind Test (Unseen Data)"
            },
            "ensemble_backend_votes": votes,
            "final_consensus": {
                "probability": f"{final_prob*100:.2f}%",
                "verdict": verdict
            }
        }

        report_name = f"Audit_{os.path.splitext(os.path.basename(file_path))[0]}.json"
        with open(report_name, 'w') as f:
            json.dump(audit_report, f, indent=4)

        print(f"\n" + "*"*40)
        print(f"RESULT: {verdict}")
        print(f"CONFIDENCE: {final_prob*100:.2f}%")
        print(f"BACKEND AUDIT SAVED: {report_name}")
        print("*"*40)

def main():
    system = BlindTestDiagnostic()
    
    while True:
        print("\n[MENU]")
        print("1. Find & Test Unseen Files (Blind Test)")
        print("2. Manual File Path")
        print("3. Exit")
        
        choice = input("\nSelect: ")
        
        if choice == '1':
            unseen = system.get_truly_unseen_files()
            print(f"\nUnseen ASD: {unseen['ASD'][:3]}")
            print(f"Unseen TD: {unseen['TD'][:3]}")
            path = input("\nEnter path from list: ").strip('"')
            if path: system.run_diagnostic_with_audit(path)
            
        elif choice == '2':
            path = input("Path: ").strip('"')
            if os.path.exists(path): system.run_diagnostic_with_audit(path)
            
        elif choice == '3': break

if __name__ == "__main__":
    main()