import pandas as pd

file_path = "results/evaluation_details.csv"

df = pd.read_csv(file_path)

# Add columns only if they do not already exist
if "hallucination_status" not in df.columns:
    df["hallucination_status"] = "PENDING"

if "human_review_notes" not in df.columns:
    df["human_review_notes"] = ""

df.to_csv(file_path, index=False)

print("Hallucination columns added successfully!")
print(df.columns.tolist())