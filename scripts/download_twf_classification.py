import os
from dotenv import load_dotenv
import pandas as pd
from sklearn.model_selection import train_test_split

load_dotenv()

from kaggle.api.kaggle_api_extended import KaggleApi

def download_and_save_dataset():
    dataset_slug = "sulphatet/twitter-financial-news"
    output_dir = "data/twfclassification"

    if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_API_TOKEN"):
        raise ValueError(
            "missing Kaggle credentials (create .env using .env.example template)"
        )

    api = KaggleApi()
    api.authenticate()
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"downloading {dataset_slug}...")
    api.dataset_download_files(dataset_slug, path=output_dir, unzip=True)

    print("splitting validation set (80% of total dataset) into 10% validation + 10% test")
    val_path = os.path.join(output_dir, "valid_data.csv")
    test_path = os.path.join(output_dir, "test_data.csv")
    df = pd.read_csv(val_path)
    val_df, test_df = train_test_split(df, test_size=0.5, random_state=0, stratify=df["label"])
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"data saved to {output_dir}")

if __name__ == "__main__":
    download_and_save_dataset()
