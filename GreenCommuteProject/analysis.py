import pandas as pd
import matplotlib.pyplot as plt

# Load processed dataset
df = pd.read_csv("data/commute_processed.csv")

print("\nDataset Preview:\n")
print(df)

# -----------------------------
# 1️⃣ Mode Distribution
# -----------------------------
plt.figure(figsize=(10,6))
plt.bar(df["Mode"], df["Total_Students"])
plt.xticks(rotation=90)
plt.title("Distribution of Students by Transport Mode")
plt.xlabel("Transport Mode")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("mode_distribution.png")
plt.show()

# -----------------------------
# 2️⃣ Eco Score Comparison
# -----------------------------
plt.figure(figsize=(10,6))
plt.bar(df["Mode"], df["Eco_Score"])
plt.xticks(rotation=90)
plt.title("Eco Score by Transport Mode")
plt.xlabel("Transport Mode")
plt.ylabel("Eco Score")
plt.tight_layout()
plt.savefig("eco_score_comparison.png")
plt.show()

# -----------------------------
# 3️⃣ Emission Comparison
# -----------------------------
plt.figure(figsize=(10,6))
plt.bar(df["Mode"], df["Estimated_Emission_per_Trip"])
plt.xticks(rotation=90)
plt.title("Estimated CO2 Emission per Trip (kg)")
plt.xlabel("Transport Mode")
plt.ylabel("CO2 Emission (kg)")
plt.tight_layout()
plt.savefig("emission_comparison.png")
plt.show()

# -----------------------------
# 4️⃣ Sustainability Ranking
# -----------------------------
df_sorted = df.sort_values(by="Eco_Score", ascending=False)

plt.figure(figsize=(10,6))
plt.bar(df_sorted["Mode"], df_sorted["Eco_Score"])
plt.xticks(rotation=90)
plt.title("Sustainability Ranking of Transport Modes")
plt.xlabel("Transport Mode")
plt.ylabel("Eco Score")
plt.tight_layout()
plt.savefig("sustainability_ranking.png")
plt.show()

print("\nEDA Analysis Completed Successfully.")
