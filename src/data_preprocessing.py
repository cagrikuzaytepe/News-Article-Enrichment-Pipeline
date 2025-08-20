import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast
from sklearn.model_selection import train_test_split

class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def load_and_preprocess_data(train_csv_path, test_csv_path, model_name, max_length, seed=42):
    try:
        df_train_full = pd.read_csv(train_csv_path)
        df_test = pd.read_csv(test_csv_path)
        print("Datasets loaded successfully.")
    except FileNotFoundError:
        print("ERROR: train.csv or test.csv not found. Please ensure they are in the correct directory.")
        return None, None, None, None, None, None, None

    tokenizer = BertTokenizerFast.from_pretrained(model_name)

    if not df_train_full.empty and 'label' in df_train_full.columns:
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            df_train_full['text'].tolist(),
            df_train_full['label'].tolist(),
            test_size=0.1,
            random_state=seed,
            stratify=df_train_full['label'].tolist()
        )
        test_texts = df_test['text'].tolist()
        test_labels = df_test['label'].tolist()

        print(f"Original training data size: {len(df_train_full)}")
        print(f"New training set size: {len(train_texts)}")
        print(f"Validation set size: {len(val_texts)}")
        print(f"Test set size: {len(test_texts)}")

        train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

        train_dataset = NewsDataset(train_encodings, train_labels)
        val_dataset = NewsDataset(val_encodings, val_labels)
        test_dataset = NewsDataset(test_encodings, test_labels)

        return train_dataset, val_dataset, test_dataset, tokenizer, train_labels, val_labels, test_labels
    else:
        print("Skipping tokenization due to missing data or 'label' column.")
        return None, None, None, None, None, None, None

