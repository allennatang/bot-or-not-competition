# Twitter Bot Detector

This project is a Machine Learning classifier designed to detect bot accounts on Twitter (X) based on tweet content and metadata. It uses a **Random Forest** algorithm trained on a combination of text features (TF-IDF) and metadata heuristics.

## Project Structure

* `bot_detection.py`: The main Python script that trains the model and generates the submission file.
* `tweets.json`: The input dataset containing tweet objects (must contain a `"posts"` list).
* `bot_ids.txt`: A text file containing the ground truth IDs of known bots (one ID per line).
* `requirements.txt`: List of Python dependencies.
* `README.md`: This documentation file.

## Setup & Installation

1.  **Prerequisites**
    Make sure you have Python 3.8+ installed.

2.  **Install Dependencies**
    Run the following command to install the required libraries:
    ```bash
    pip install -r requirements.txt
    ```

## Configuration

Before running the script, open `bot_detection.py` and modify the **Configuration Block** at the top to match your team details:

```python
# ================= CONFIGURATION =================
TEAM_NAME = "MyTeamName"  # <--- Replace with your team name
DATASET_LANG = "fr"       # 'en' for English, 'fr' for French
INPUT_FILE = "tweets.json"
BOT_IDS_FILE = "bot_ids.txt"
# =================================================