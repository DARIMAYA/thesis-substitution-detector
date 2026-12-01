import json
from pathlib import Path
from typing import Dict, List 

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cointegrated/rubert-base-cased-nli-threeway"

class PairsDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer, max_len: int = 256):
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.records[idx]
        encoded = self.tokenizer(
            item["thesis"],
            item["reply"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        out = {k: v.squeeze(0) for k, v in encoded.items()}
        if "label" in item:
            out["labels"] = torch.tensor(int(item["label"]), dtype=torch.long)
        return out


class NLISubstitutionEncoder:
    """Cross-Encoder на базе RuBERT-NLI для оценки логической связи тезиса и ответа."""

    def __init__(self, model_name: str = MODEL_NAME, num_labels: int = 3, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=(num_labels != 3),
        ).to(self.device)
        self.id2label = self.model.config.id2label

    @torch.inference_mode()
    def predict_zero_shot(self, thesis: str, reply: str) -> Dict[str, float]:
        """Возвращает вероятности entailment / contradiction / neutral для пары реплик."""
        self.model.eval()
        inputs = self.tokenizer(
            thesis,
            reply,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        return {self.id2label[i]: round(probs[i], 4) for i in range(len(probs))}

    def fine_tune(self, train_records: List[Dict], epochs: int = 3, batch_size: int = 8, lr: float = 2e-5):
        """Дообучает Cross-Encoder на бинарную задачу: 0 = честный ответ, 1 = подмена тезиса."""
        dataset = PairsDataset(train_records, self.tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / len(loader):.4f}")


def load_jsonl(path: str | Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    sample_data = load_jsonl("data/sample/mini_pairs.jsonl")
    encoder = NLISubstitutionEncoder(num_labels=3)

    print("\n=== Проверка дообучения на mini_pairs.jsonl ===")
    encoder.fine_tune(sample_data, epochs=2, batch_size=4, lr=2e-5)
    scores_after = encoder.predict_zero_shot(sample_data[0]["thesis"], sample_data[0]["reply"])
    print(f"После fine-tune для id=1 -> {scores_after}")


    print("=== Zero-shot NLI проверка на первых 4 примерах ===")
    for row in sample_data[:4]:
        scores = encoder.predict_zero_shot(row["thesis"], row["reply"])
        print(f"[id={row['id']} | label={row['label']} ({row['fallacy_type']})] -> {scores}")