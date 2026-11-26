# 🗺️ Ionic Conductivity Pipeline - Easy Navigation Guide

Welcome to the newly organized workspace! This guide will help you (or any collaborator) quickly find data, models, and scripts without getting lost in old files.

---

## 📂 Folder Overview

Everything you need is neatly packed inside the `Ionic_Conductivity_Pipeline` folder. Here is where everything lives:

### 1. `data/` 📊 (Your Experimental Data)

_This folder contains all the physical material data you are testing against._

- **`Obliex.csv`** — The master list of your 321 target materials and their properties.
- **`obliex_predictions_comparison.csv`** — The old baseline model's results (used to compare against the new model).
- **`cifs/`** _(folder)_ — Contains the 321 individual `.cif` physical structure files extracted for your dataset.

### 2. `pretrained_models/` 🧠 (The Brains)

_This folder holds the model weights that were pre-trained on the massive 9,956+ computational dataset._

- **`v5_base_models.pkl` & `v5_mlp_models.pkl`** — The sub-models that make up Model 1.
- **`v5_meta_model.pkl`** — The final layer of Model 1 that predicts Activation Energy ($E_a$).
- **`v5_quantile_transformer.pkl`** — The scaler used to normalize data before feeding into Model 1.
- **`v5_model2_A.pkl`** — Model 2, which predicts the pre-exponential factor ($A$ or $\sigma_0$).

### 3. `scripts/` ⚙️ (The Code)

_This is where you actually run things. The scripts are entirely self-contained._

- **`inference_final.py`** — **(Step 1)** Run this to establish the raw baseline metrics _before_ doing any fine-tuning.
- **`finetuning_dual_models.py`** — **(Step 2)** Run this to adapt (fine-tune) Model 2 to the experimental domain using a low learning rate.
- **`obliex_model_comparison_cpu.py`** — **(Step 3)** Run this to perform a Temperature Sweep ($300K \rightarrow 750K$) and calculate the _true_ accuracy of the models against the physical $\sigma$ (Conductivity) values.

### 4. `notebooks_original_training/` 📓 (The Original Training Code)

_These are your final `.ipynb` Notebook files where the models were originally built and trained on your `Dataset/`._

- **`surrogate_model_v5_fixed.ipynb`** — The final notebook that trained Model 1.
- **`surrogate_model_2_v2.ipynb`** — The final notebook that trained Model 2.
- **`obliex_model_comparison_fixed.ipynb`** — The legacy notebook version of the comparison script.
  _(Note: These are included purely for historical record or if you ever need to re-train the models from zero! Everything else you need for the testing pipeline is in `scripts/`)._

### 5. `outputs/` 💾 (The Results)

_Whenever you run a script, the charts, logs, and new models are saved here automatically._

- **`extracted_features.pkl`** — Cached `matminer` features so you don't have to re-read the CIF files every time.
- **`finetuned_model2_final.pkl`** — The newly updated Model 2 generated after running the fine-tuning script.
- **`finetuning_results_final.csv` & `inference_results_final.pkl`** — The raw metric logs.
- _(Note: When you run the comparison script, new plots like `obliex_comparison_cpu.png` will appear here!)_

### 5. `docs/` 📄 (Documentation)

- **`PIPELINE_SUMMARY.md`** — A detailed, publication-ready explanation of the math, data leakage prevention, and methodology used in this pipeline.

---

## 🚀 How to Run the Pipeline

Open your terminal, ensure your virtual environment is active, and run the scripts from the root of the workspace:

1. **Test the raw pretrained models:**
   ```bash
   python Ionic_Conductivity_Pipeline/scripts/inference_final.py
   ```
2. **Fine-tune the models on your setup:**
   ```bash
   python Ionic_Conductivity_Pipeline/scripts/finetuning_dual_models.py
   ```
3. **Compare vs True Conductivity (Arrhenius Sweep):**
   ```bash
   python Ionic_Conductivity_Pipeline/scripts/obliex_model_comparison_cpu.py
   ```

_(P.S. All old and cluttered notebooks/scripts from previous debug sessions have been safely stowed away in the `_Archive_Old_Files` folder at the root of your workspace. They are not deleted, just hidden out of the way!)_
