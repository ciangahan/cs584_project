import os
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def download_and_save_dataset():
    dataset_name = "zeroshot/twitter-financial-news-sentiment"
    output_dir = "data/twfsentiment"
    
    os.makedirs(output_dir, exist_ok=True)

    dataset = load_dataset(dataset_name)
    
    for split_name, split_data in dataset.items():
        df = split_data.to_pandas()

        if split_name == "validation":
            val_path = os.path.join(output_dir, "valid.csv")
            test_path = os.path.join(output_dir, "test.csv")
            val_df, test_df = train_test_split(df, test_size=0.5, random_state=0, stratify=df["label"])
            val_df.to_csv(val_path, index=False)
            test_df.to_csv(test_path, index=False)
            print(f"saved validation split to: {val_path} ({len(val_df)} rows)")
            print(f"saved test split to: {test_path} ({len(test_df)} rows)")
        else:
            file_path = os.path.join(output_dir, f"{split_name}.csv")
            df.to_csv(file_path, index=False)
            print(f"saved {split_name} split to: {file_path} ({len(df)} rows)")

if __name__ == "__main__":
    download_and_save_dataset()
