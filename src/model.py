import torch
from transformers import BertForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score

def load_bert_model(model_name, num_labels, device):
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    model.to(device)
    print(f"BERT model '{model_name}' loaded for {num_labels}-class classification.")
    return model

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1
    }

def save_model_and_tokenizer(model, tokenizer, path):
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"Model and tokenizer saved to {path}")

def load_model_and_tokenizer(path, model_name, num_labels, device):
    try:
        model = BertForSequenceClassification.from_pretrained(path)
        # tokenizer is loaded in data_preprocessing.py
        model.to(device)
        print(f"Model loaded successfully from {path}")
        return model
    except Exception as e:
        print(f"Error loading model from {path}: {e}")
        print(f"Using base BERT model '{model_name}' for sequence classification (will perform poorly without fine-tuning).")
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        model.to(device)
        return model
