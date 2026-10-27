import os
from dotenv import load_dotenv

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
    print(f"data saved to {output_dir}")

if __name__ == "__main__":
    download_and_save_dataset()
