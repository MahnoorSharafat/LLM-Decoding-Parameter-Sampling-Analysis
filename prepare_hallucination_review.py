import pandas as pd

# Load evaluation results
df = pd.read_csv("results/evaluation_details.csv")

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

print("Available columns:")
print(df.columns.tolist())

# Check required columns
required = ["model", "configuration", "category", "response"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Select factual responses
factual_df = df[
    df["category"].astype(str).str.strip().str.lower() == "factual"
].copy()

# Create review dataset
review_df = factual_df[
    ["model", "configuration", "response"]
].copy()

review_df["hallucination_status"] = "PENDING"
review_df["human_review_notes"] = ""

# Save review file
review_df.to_csv(
    "results/hallucination_review.csv",
    index=False
)

print("\nHallucination review file created successfully!")
print("Total factual responses:", len(review_df))
print("\nResponses per model:")
print(review_df.groupby("model").size())