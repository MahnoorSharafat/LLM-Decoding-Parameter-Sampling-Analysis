
import pandas as pd
from pathlib import Path

file_path = Path("results/hallucination_review.csv")

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

# Clean text fields
df["model"] = df["model"].astype(str).str.strip().str.lower()
df["configuration"] = df["configuration"].astype(str).str.strip().str.lower()

# Identify repetition number within each model/configuration
df["repetition"] = df.groupby(
    ["model", "configuration"]
).cumcount() + 1

# These labels are based on the 48 responses reviewed earlier.
# YES = factual error identified; NO = no factual error identified.
df["hallucination_status"] = "NO"
df["human_review_notes"] = ""

# Two Qwen responses had a misleading omission about who walked on the Moon.
qwen_mask = df["model"].str.contains("qwen")

error_1 = (
    qwen_mask
    & (df["configuration"] == "baseline")
    & (df["repetition"] == 3)
)

error_2 = (
    qwen_mask
    & (df["configuration"] == "temp_05")
    & (df["repetition"] == 1)
)

df.loc[error_1, "hallucination_status"] = "YES"
df.loc[error_1, "human_review_notes"] = (
    "Misleading omission: response implies Buzz Aldrin was the only person who walked on the Moon."
)

df.loc[error_2, "hallucination_status"] = "YES"
df.loc[error_2, "human_review_notes"] = (
    "Misleading omission: response implies Buzz Aldrin was the only person who walked on the Moon."
)

# Save the updated review file
df.drop(columns=["repetition"], inplace=True)
df.to_csv(file_path, index=False)

print("Hallucination labels updated successfully!")
print(df.groupby(["model", "hallucination_status"]).size())
