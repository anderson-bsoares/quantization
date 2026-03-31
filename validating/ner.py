from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from tqdm import tqdm

import numpy as np

import torch

dataset = load_dataset("peluz/lener_br", split="test")
tokenizer = AutoTokenizer.from_pretrained("wallacelw/ModBERTBr")

label_list = dataset.features["ner_tags"].feature.names

MODEL_PATH  = f"{default_path}/NER"

true_labels_global = []

for ex in dataset:
    true_labels_global.append([label_list[tag] for tag in ex["ner_tags"]])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32,
    device_map=DEVICE
)

warmup_batch = dataset[:BATCH_SIZE]
warmup_texts = warmup_batch["tokens"]

warmup_inputs = tokenizer(
    warmup_texts,
    is_split_into_words=True,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
).to(DEVICE)

all_predictions = []
latencies = []

start_ev = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
end_ev   = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

with torch.no_grad():
    for i in tqdm(range(0, len(dataset), BATCH_SIZE), desc=f"Exec 1"):
        batch = dataset[i : i + BATCH_SIZE]
        texts = batch["tokens"]

        inputs = tokenizer(
            texts,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(DEVICE)

        if torch.cuda.is_available():
            start_ev.record()

        outputs = model(**inputs)

        if torch.cuda.is_available():
            end_ev.record()

            torch.cuda.synchronize()
            batch_time_ms = start_ev.elapsed_time(end_ev)

            n_examples = len(texts)
            latencies.extend([batch_time_ms / n_examples] * n_examples)

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()

        for j in range(len(texts)):
            word_ids = inputs.word_ids(batch_index=j)
            pred_ids = predictions[j]

            pred_labels = []
            prev_word_idx = None

            for k, word_idx in enumerate(word_ids):
                if word_idx is None or word_idx == prev_word_idx:
                    continue

                pred_labels.append(label_list[pred_ids[k]])
                prev_word_idx = word_idx

            all_predictions.append(pred_labels)

precision = precision_score(true_labels_global, all_predictions)
recall    = recall_score(true_labels_global, all_predictions)
f1_micro  = f1_score(true_labels_global, all_predictions)

vram_peak = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
lat_avg_ms = np.mean(latencies) if latencies else 0.0

print(f"Execução {r+1} concluída → F1-micro: {f1_micro:.4f}")
print(f"Execução concluída - Latência: {lat_avg_ms}")
print(f"Execução concluída - Memória: {vram_pico}")