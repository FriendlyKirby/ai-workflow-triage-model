"""Fine-tune optional transformer classifiers for workflow triage."""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


RANDOM_STATE = 42
DATA_PATH = Path("data") / "synthetic_requests.csv"
OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "transformer_models"
TEST_SPLIT_PATH = OUTPUT_DIR / "transformer_test_split.csv"

TEXT_COLUMN = "request_text"
LABEL_COLUMNS = ["department", "privacy_risk", "ai_suitability"]


class TextClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def parse_args():
    parser = ArgumentParser(description="Fine-tune optional transformer classifiers.")
    parser.add_argument(
        "--label",
        choices=LABEL_COLUMNS + ["all"],
        default="all",
        help="Which label to train. Defaults to all.",
    )
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Hugging Face model name to fine-tune.",
    )
    parser.add_argument("--epochs", type=float, default=2, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--max-length", type=int, default=128, help="Maximum token length.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate. Department classification may benefit from more epochs.",
    )
    return parser.parse_args()


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run python src/generate_dataset.py first."
        )

    dataset = pd.read_csv(DATA_PATH)
    required_columns = [TEXT_COLUMN] + LABEL_COLUMNS
    missing_columns = [col for col in required_columns if col not in dataset.columns]

    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return dataset[required_columns].dropna().reset_index(drop=True)


def split_dataset(dataset):
    stratify_labels = dataset[LABEL_COLUMNS].agg(" | ".join, axis=1)

    try:
        return train_test_split(
            dataset,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=stratify_labels,
        )
    except ValueError:
        return train_test_split(
            dataset,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=dataset["privacy_risk"],
        )


def build_label_maps(values):
    labels = sorted(values.unique())
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {str(index): label for label, index in label_to_id.items()}
    return label_to_id, id_to_label


def train_label(label, train_data, args):
    label_to_id, id_to_label = build_label_maps(train_data[label])
    train_labels = train_data[label].map(label_to_id).to_numpy()

    print(f"Training transformer classifier for: {label}")
    print(f"Model: {args.model_name}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Classes: {', '.join(label_to_id.keys())}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_to_id),
        id2label={int(key): value for key, value in id_to_label.items()},
        label2id=label_to_id,
    )

    train_dataset = TextClassificationDataset(
        train_data[TEXT_COLUMN].tolist(),
        train_labels,
        tokenizer,
        args.max_length,
    )

    output_path = MODEL_DIR / label
    training_args = TrainingArguments(
        output_dir=str(output_path / "trainer_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=RANDOM_STATE,
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
    trainer.train()

    output_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)

    mapping_path = output_path / "label_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {
                "label": label,
                "label_to_id": label_to_id,
                "id_to_label": id_to_label,
                "base_model": args.model_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved transformer model to {output_path}")
    print(f"Saved label mapping to {mapping_path}")


def main():
    args = parse_args()
    set_seed(RANDOM_STATE)

    device_name = "GPU" if torch.cuda.is_available() else "CPU"
    print(f"Using device: {device_name}")

    dataset = load_dataset()
    train_data, test_data = split_dataset(dataset)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(TEST_SPLIT_PATH, index=False)

    selected_labels = LABEL_COLUMNS if args.label == "all" else [args.label]

    print(f"Dataset size: {len(dataset)}")
    print(f"Train size: {len(train_data)}")
    print(f"Test size: {len(test_data)}")
    print(f"Saved transformer test split to {TEST_SPLIT_PATH}")
    print()

    for label in selected_labels:
        train_label(label, train_data, args)
        print()


if __name__ == "__main__":
    main()
