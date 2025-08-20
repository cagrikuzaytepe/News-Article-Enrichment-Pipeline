import os
import torch
import pandas as pd
from tqdm.notebook import tqdm # Using tqdm.notebook for Jupyter-like progress bars

from src.data_preprocessing import load_and_preprocess_data, NewsDataset
from src.model import load_bert_model, compute_metrics, save_model_and_tokenizer, load_model_and_tokenizer
from src.train import train_model, evaluate_model
from src.gemini_integration import configure_gemini_api, get_title_and_polished_article_gemini

# Configuration
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
SEED = 42
BERT_MODEL_PATH = "./fine_tuned_bert_classifier"
OUTPUT_DIR = './results_bert_classifier'
LOGGING_DIR = './logs_bert_classifier'

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Set random seeds for reproducibility
import numpy as np
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Label mapping for AG News dataset
label_map = {
    0: 'World',
    1: 'Sports',
    2: 'Business',
    3: 'Sci/Tech'
}
inverse_label_map = {v: k for k, v in label_map.items()}

def process_article_pipeline(article_text, bert_model, bert_tokenizer, gemini_llm, max_bert_len=MAX_LENGTH):
    """
    Processes a single article: predicts category and generates title/polished content.
    """
    results = {
        "category": "Error: Category prediction failed",
        "title": "Error: Title generation failed",
        "article": "Error: Article generation failed"
    }

    # 1. Category Prediction
    if bert_model and bert_tokenizer:
        try:
            inputs = bert_tokenizer(article_text, return_tensors="pt", padding=True, truncation=True, max_length=max_bert_len)
            inputs = {k: v.to(bert_model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = bert_model(**inputs)
                logits = outputs.logits
                prediction_numeric = torch.argmax(logits, dim=-1).item()
            results["category"] = label_map.get(prediction_numeric, "Unknown Category")
        except Exception as e:
            print(f"Error in BERT prediction: {e}")
            results["category"] = f"Error in BERT prediction: {e}"
    else:
        results["category"] = "BERT model not available for prediction."


    # 2. Title and Polished Article Generation
    if gemini_llm:
        try:
            generated_title, polished_article = get_title_and_polished_article_gemini(article_text, gemini_llm)
            results["title"] = generated_title
            results["article"] = polished_article
        except Exception as e:
            print(f"Error in Gemini processing: {e}")
            results["title"] = f"Error in Gemini processing: {e}"
            results["article"] = f"Error in Gemini processing: {e}"
    else:
        results["title"] = "Gemini model not available for generation."
        results["article"] = "Gemini model not available for generation."

    return results

def main():
    # --- Part 1: Category Classification ---
    print("--- Part 1: Category Classification ---")

    # Load and preprocess data
    train_dataset, val_dataset, test_dataset, tokenizer, _, _, _ = load_and_preprocess_data(
        train_csv_path="data/train.csv",
        test_csv_path="data/test.csv",
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
        seed=SEED
    )

    if train_dataset is None:
        print("Data loading and preprocessing failed. Exiting.")
        return

    # Load BERT model
    num_labels = len(label_map)
    model = load_bert_model(MODEL_NAME, num_labels, device)

    # Train model
    trainer, _ = train_model(model, train_dataset, val_dataset, OUTPUT_DIR, LOGGING_DIR, compute_metrics)

    # Save the best model
    save_model_and_tokenizer(trainer.model, tokenizer, BERT_MODEL_PATH)

    # Load the best model for evaluation and inference
    loaded_model = load_model_and_tokenizer(BERT_MODEL_PATH, MODEL_NAME, num_labels, device)

    # Evaluate on test set
    evaluate_model(trainer, test_dataset, label_map)

    # Classify first 5 test samples
    print("\nClassifying first 5 samples from test.csv:")
    df_test = pd.read_csv("data/test.csv") # Reload df_test for this section
    sample_texts = df_test['text'].tolist()[:5]
    sample_true_labels_numeric = df_test['label'].tolist()[:5]

    for i, text in enumerate(sample_texts):
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = loaded_model(**inputs)
            logits = outputs.logits
            prediction_numeric = torch.argmax(logits, dim=-1).item()

        true_label_text = label_map.get(sample_true_labels_numeric[i], "Unknown")
        predicted_label_text = label_map.get(prediction_numeric, "Unknown")

        print(f"\nSample {i+1}:")
        print(f"  Text: {text[:150]}...")
        print(f"  True Category: {true_label_text} (ID: {sample_true_labels_numeric[i]}) ")
        print(f"  Predicted Category: {predicted_label_text} (ID: {prediction_numeric})")

    # --- Part 2: Title and Well-Written Article Generation (Gemini) ---
    print("\n--- Part 2: Title and Well-Written Article Generation (Gemini) ---")

    # Configure Gemini API
    gemini_model = configure_gemini_api()
    if gemini_model is None:
        print("Gemini model not available. Skipping Gemini integration.")
    else:
        print("Gemini model is ready.")
        # Test Gemini function with a sample article
        sample_article_for_gemini = df_test['text'].iloc[0] if len(df_test) > 0 else "This is a sample news article about AI. AI is rapidly evolving."
        print(f"\nOriginal Article Snippet for Gemini:\n{sample_article_for_gemini[:300]}...\n")

        generated_title, polished_article = get_title_and_polished_article_gemini(sample_article_for_gemini, gemini_model)

        print("--- Generated Output ---")
        print(f"Generated Title:\n{generated_title}\n")
        print(f"Polished Article Snippet:\n{polished_article[:500]}...\n")

    # --- Part 3: Combining 2 Tasks ---
    print("\n--- Part 3: Combining 2 Tasks ---")

    # Process last 5 training samples through the combined pipeline
    if df_test.empty or 'text' not in df_test.columns:
        print("Test data (df_test) is not available or 'text' column is missing. Skipping processing of last 5 samples.")
        final_results_list = []
    else:
        last_5_test_samples = df_test['text'].tail(5).tolist()

        final_results_list = []
        print(f"\nProcessing the last {len(last_5_test_samples)} samples from test.csv...\n")
        for i, article_content in enumerate(tqdm(last_5_test_samples, desc="Processing Articles")):
            print(f"--- Processing Sample {i+1} ---")
            print(f"Original Text Snippet: {article_content[:150]}...")

            processed_output = process_article_pipeline(article_content, loaded_model, tokenizer, gemini_model, MAX_LENGTH)

            final_results_list.append(processed_output)
            print(f"Predicted Category: {processed_output['category']}")
            print(f"Generated Title: {processed_output['title']}")
            print(f"Generated Article Snippet: {str(processed_output['article'])[:150]}...")
            print("-" * 30 + "\n")

    print("\nPipeline execution complete.")

if __name__ == "__main__":
    main()
