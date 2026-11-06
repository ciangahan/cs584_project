## Setup

Using UV to manage environment. Ensure it is installed

### Install Dependencies

```
uv sync
```

### Set up Kaggle Creds

Go to Kaggle account and click Create API Token. Paste the details into a new `.env` file:

```
cp .env.example .env
```

Fill in the `.env` file with the key details:

```text
KAGGLE_USERNAME=kaggle_username
KAGGLE_API_TOKEN=api_key_string
```

### Run Data Gathering Scripts

```
uv run scripts/download_twf_sentiment.py
uv run scripts/download_twf_classification.py
```

### Run Tokenizer Scripts

```
uv run scripts/tokenizer_classification.py
uv run scripts/tokenizer_sentiment.py
```
