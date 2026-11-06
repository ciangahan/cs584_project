import os
import pandas as pd
from datasets import load_dataset

def download_and_save_dataset():
    dataset_name = "zeroshot/twitter-financial-news-sentiment"
    output_dir = "data/twfsentiment"
    
    os.makedirs(output_dir, exist_ok=True)

    dataset = load_dataset(dataset_name)
    
    for split_name, split_data in dataset.items():
        df = split_data.to_pandas()
        
        file_path = os.path.join(output_dir, f"{split_name}.csv")
        df.to_csv(file_path, index=False)
        print(f"saved {split_name} split to: {file_path} ({len(df)} rows)")

if __name__ == "__main__":
    download_and_save_dataset()
