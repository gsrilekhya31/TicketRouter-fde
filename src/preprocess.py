
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import re

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Input and output paths
INPUT_FILE = ROOT / "data/raw/tickets.csv"
OUTPUT_DIR = ROOT / "data/processed"

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Total records:", len(df))

# Combine subject and description
df["text"] = df["subject"].fillna("") + " " + df["description"].fillna("")

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text"] = df["text"].apply(clean_text)

# Select required columns
df = df[["ticket_id", "text", "queue"]]

# Remove missing and duplicate records
df = df.dropna()
df = df.drop_duplicates()

# Split dataset
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["queue"]
)

# Save datasets
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("Preprocessing completed!")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
