import pandas as pd
import numpy as np
import os

np.random.seed(42)

n_samples = 200

hours_studied = np.random.uniform(1, 10, n_samples)
attendance = np.random.uniform(60, 100, n_samples)
sleep_hours = np.random.uniform(4, 9, n_samples)
prev_score = np.random.uniform(40, 90, n_samples)

final_score = (
    5 * hours_studied +
    0.3 * attendance +
    2 * sleep_hours +
    0.5 * prev_score +
    np.random.normal(0, 5, n_samples)
)

data = pd.DataFrame({
    "hours_studied": hours_studied,
    "attendance": attendance,
    "sleep_hours": sleep_hours,
    "prev_score": prev_score,
    "final_score": final_score
})

# ✅ absolute-safe path handling
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

data.to_csv(os.path.join(DATA_DIR, "student_scores.csv"), index=False)

print("Dataset generated and saved to data/student_scores.csv")
