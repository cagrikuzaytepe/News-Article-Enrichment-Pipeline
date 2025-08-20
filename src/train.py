import torch
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
from sklearn.metrics import classification_report


def train_model(model, train_dataset, val_dataset, output_dir, logging_dir, compute_metrics):
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5, # Set to 5 as per final chosen parameters in notebook
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        warmup_steps=500,
        weight_decay=0.01, # Set to 0.01 as per final chosen parameters in notebook
        logging_dir=logging_dir,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1, early_stopping_threshold=0.001)]
    )

    print("Starting BERT model training...")
    train_result = trainer.train()
    print("Training finished.")
    return trainer, train_result

def evaluate_model(trainer, test_dataset, label_map):
    print("Evaluating on the test set...")
    test_predictions = trainer.predict(test_dataset)

    predicted_labels = test_predictions.predictions.argmax(-1)
    true_labels = test_predictions.label_ids

    # Compute metrics using the compute_metrics function from model.py
    metrics = trainer.compute_metrics(test_predictions)

    print(f"\nTest Set Evaluation Results:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1 Score (Macro): {metrics['f1']:.4f}")

    print("\nClassification Report (Test Set):")
    target_names = [label_map[i] for i in range(len(label_map))]
    print(classification_report(true_labels, predicted_labels, target_names=target_names, digits=4))

    return metrics
