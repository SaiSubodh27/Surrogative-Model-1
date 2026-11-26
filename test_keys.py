import subprocess
import json
import os

cmd = [".venv/Scripts/python.exe", "Ionic_Conductivity_Predictor/predict_ionic_conductivity.py", 
       "--cif", "benchmark_and_limitations_results/comprehensive_evaluation/test_cifs/LGPS.cif",
       "--details-json", "test_out.json"]

subprocess.run(cmd, capture_output=True, text=True)

with open("test_out.json", "r") as f:
    d = json.load(f)
    print("KEYS:", list(d.keys()))
    if "features" in d:
        print("Feature keys count:", len(d["features"]))
    if "imputed_features" in d:
        print("Imputed Feature keys count:", len(d["imputed_features"]))
    print("Base:", d.get("base_model_prediction_log10_S_cm"))
    print("V6:", d.get("v6_corrected_prediction_log10_S_cm"))
