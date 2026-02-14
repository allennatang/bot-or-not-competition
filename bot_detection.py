import json
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from scipy.sparse import hstack

# ================= CONFIGURATION =================
TEAM_NAME = "botsbotsbots"  
DATASET_LANG = "fr"       
INPUT_FILE = "data/dataset.posts&users.31.json"
BOT_IDS_FILE = "data/dataset.bots.31.txt"
# =================================================

# --- 1. Load Data ---
print("Loading data...")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Create DataFrame from the "posts" list
df = pd.DataFrame(data['posts'])

# Load known bot IDs for training labels
with open(BOT_IDS_FILE, 'r', encoding='utf-8') as f:
    bot_ids = set(line.strip() for line in f)

# --- 2. Labeling ---
# Label: 1 if author_id is in the bot list, 0 otherwise
df['label'] = df['author_id'].apply(lambda x: 1 if str(x) in bot_ids else 0)

# --- 3. Feature Engineering ---
print("Extracting features...")

def extract_meta_features(row):
    text = row.get('text', '')
    return pd.Series({
        'text_length': len(text),
        'num_hashtags': text.count('#'),
        'num_mentions': text.count('@'),
        'has_link': 1 if 'http' in text else 0,
        'hour_of_day': pd.to_datetime(row['created_at']).hour
    })

meta_features = df.apply(extract_meta_features, axis=1)

# TF-IDF Features
clean_text = df['text'].apply(lambda x: re.sub(r'http\S+', '', str(x)).lower())
tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
text_features = tfidf.fit_transform(clean_text)

# Combine Features
X = hstack([text_features, meta_features.values])
y = df['label']

# --- 4. Train & Evaluate ---
# We split to evaluate performance, but we also want to track WHICH users are in X_test
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.2, random_state=42
)

print("Training model...")
clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
clf.fit(X_train, y_train)

# Predict on the test set
y_pred = clf.predict(X_test)

print("\nModel Evaluation (Internal Test):")
print(classification_report(y_test, y_pred))

# --- 5. Generate Submission File ---
print("Generating submission file...")

# 1. Identify which rows in X_test were predicted as bots (Class 1)
# We use idx_test to map back to the original DataFrame to get Author IDs
test_df = df.loc[idx_test].copy()
test_df['predicted_label'] = y_pred

# 2. Filter for bots
detected_bots = test_df[test_df['predicted_label'] == 1]

# 3. Get unique Author IDs
# We use set() to remove duplicates because a bot might have multiple tweets
unique_bot_ids = set(detected_bots['author_id'].unique())

# 4. Write to file
output_filename = f"{TEAM_NAME}.detections.{DATASET_LANG}.txt"

with open(output_filename, 'w', encoding='utf-8') as f:
    for bot_id in unique_bot_ids:
        f.write(f"{bot_id}\n")

print(f"\nSUCCESS! Found {len(unique_bot_ids)} unique bots.")
print(f"File saved as: {output_filename}")