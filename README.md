

## Dataset
**Name:** Heart Disease  
**Source:** Kaggle — https://www.kaggle.com/datasets/data855/heart-disease  
**File used:** `heart.csv` → place at `data/raw/heart.csv`

Columns (typical combined heart-disease schema):
- age, sex, cp, trestbps, chol, fbs, restecg, thalach,
  exang, oldpeak, slope, ca, thal, target

`target` = 1 → presence of heart disease, 0 → no disease.

## Environment Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
