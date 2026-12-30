import pandas as pd
import matplotlib.pyplot as plt

# Load our analysis results
df = pd.read_csv("results/variation_results.csv")

# Temperature configurations
temperatures = {
    "temp_0": 0.0,
    "temp_05": 0.5,
    "baseline": 0.7,
    "temp_10": 1.0
}

# Select temperature experiments
temp_df = df[df["configuration"].isin(temperatures)].copy()

temp_df["temperature"] = temp_df["configuration"].map(temperatures)

# Calculate average similarity for each model
summary = temp_df.groupby(
    ["model", "temperature"]
)["similarity"].mean().reset_index()

# Create graph
for model, group in summary.groupby("model"):

    group = group.sort_values("temperature")

    plt.plot(
        group["temperature"],
        group["similarity"],
        marker="o",
        label=model
    )

plt.title("Effect of Temperature on Response Similarity")
plt.xlabel("Temperature")
plt.ylabel("Average Text Similarity")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()

# Save graph
plt.savefig(
    "results/temperature_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# ====================================
# TOP-K COMPARISON
# ====================================

topk_values = {
    "topk_10": 10,
    "baseline": 40,
    "topk_80": 80
}

topk_df = df[
    df["configuration"].isin(topk_values)
].copy()

topk_df["top_k"] = topk_df["configuration"].map(topk_values)

summary = topk_df.groupby(
    ["model", "top_k"]
)["similarity"].mean().reset_index()

# Create a separate graph
plt.figure(figsize=(8, 5))

for model, group in summary.groupby("model"):

    group = group.sort_values("top_k")

    plt.plot(
        group["top_k"],
        group["similarity"],
        marker="o",
        label=model
    )

plt.title("Effect of Top-K on Response Similarity")
plt.xlabel("Top-K")
plt.ylabel("Average Text Similarity")
plt.xticks([10, 40, 80])
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()

plt.savefig(
    "results/topk_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# ====================================
# TOP-P COMPARISON
# ====================================

topp_values = {
    "topp_05": 0.5,
    "baseline": 0.9,
    "topp_10": 1.0
}

topp_df = df[
    df["configuration"].isin(topp_values)
].copy()

topp_df["top_p"] = topp_df["configuration"].map(topp_values)

summary = topp_df.groupby(
    ["model", "top_p"]
)["similarity"].mean().reset_index()

# Create graph
plt.figure(figsize=(8, 5))

for model, group in summary.groupby("model"):

    group = group.sort_values("top_p")

    plt.plot(
        group["top_p"],
        group["similarity"],
        marker="o",
        label=model
    )

plt.title("Effect of Top-P on Response Similarity")
plt.xlabel("Top-P")
plt.ylabel("Average Text Similarity")
plt.xticks([0.5, 0.9, 1.0])
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()

plt.savefig(
    "results/topp_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ====================================
# STRUCTURED OUTPUT VALIDITY GRAPH
# ====================================

# Load evaluation results
evaluation_df = pd.read_csv("results/evaluation_details.csv")

# Select only structured output experiments
structured_df = evaluation_df[
    evaluation_df["category"] == "structured"
].copy()

# Calculate validity percentage for each model/configuration
structured_summary = structured_df.groupby(
    ["model", "configuration"]
)["automatic_pass"].mean().reset_index()

# Convert to percentage
structured_summary["validity_percentage"] = (
    structured_summary["automatic_pass"] * 100
)

# Plot graph
plt.figure(figsize=(10, 5))

for model, group in structured_summary.groupby("model"):

    plt.plot(
        group["configuration"],
        group["validity_percentage"],
        marker="o",
        label=model
    )

plt.title("Structured Output Validity Across Configurations")
plt.xlabel("Decoding Configuration")
plt.ylabel("Valid JSON Responses (%)")

plt.ylim(0, 105)
plt.grid(True, alpha=0.3)
plt.legend()

plt.savefig(
    "results/structured_output_validity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Hallucination / factual error rate per decoding setting

df_h = pd.read_csv("results/hallucination_review.csv")

df_h.columns = df_h.columns.str.strip()

df_h["hallucination_status"] = (
    df_h["hallucination_status"]
    .astype("string")
    .str.strip()
    .str.upper()
)

# Only reviewed responses
reviewed = df_h[
    df_h["hallucination_status"].isin(["YES", "NO"])
].copy()

if reviewed.empty:
    print("No reviewed responses found!")
else:
    # Group by model AND configuration
    summary = reviewed.groupby(
        ["model", "configuration"]
    ).agg(
        total_reviewed=("hallucination_status", "count"),
        hallucinated=(
            "hallucination_status",
            lambda x: (x == "YES").sum()
        )
    ).reset_index()

    summary["hallucination_rate"] = (
        summary["hallucinated"] /
        summary["total_reviewed"] * 100
    )

    print("\nHallucination Rate Per Setting:")
    print(summary.to_string(index=False))

    # Prepare graph
    pivot = summary.pivot(
        index="configuration",
        columns="model",
        values="hallucination_rate"
    )

    setting_order = [
        "baseline", "temp_0", "temp_05", "temp_10",
        "topk_10", "topk_80", "topp_05", "topp_10"
    ]

    pivot = pivot.reindex(setting_order)

    # Plot
    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("Factual Error Rate Per Decoding Setting")
    ax.set_xlabel("Decoding Settings")
    ax.set_ylabel("Factual Error Rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Model")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        "results/hallucination_per_setting.png",
        dpi=300
    )

    plt.show()
