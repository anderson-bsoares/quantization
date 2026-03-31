from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from datasets import load_dataset

import numpy as np

import torch

dataset = load_dataset("nilc-nlp/assin2", split="test")
tokenizer = AutoTokenizer.from_pretrained("wallacelw/ModBERTBr")

MODEL_PATH = f"{default_path}/RTE"

true_labels = np.array(dataset["entailment_judgment"])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32,
    device_map=DEVICE
)

BATCH_SIZE = 4

warmup_batch = dataset[:BATCH_SIZE]

w_inputs = tokenizer(warmup_batch['premise'], warmup_batch['hypothesis'],
                      padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)

predictions, latencies = [], []
start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

with torch.no_grad():
    for i in range(0, len(dataset), BATCH_SIZE):
        batch = dataset[i : i + BATCH_SIZE]
        inputs = tokenizer(batch['premise'], batch['hypothesis'],
                            padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)

        start_ev.record()
        outputs = model(**inputs)
        end_ev.record()

        torch.cuda.synchronize()
        latencies.append(start_ev.elapsed_time(end_ev) / 1000.0)

        logits = outputs.logits
        batch_preds = torch.argmax(logits, dim=-1).cpu().numpy()

        if np.isscalar(batch_preds):
            predictions.append(batch_preds)
        else:
            predictions.extend(batch_preds)

acc = accuracy_score(true_labels, predictions)
f1_macro = f1_score(true_labels, predictions, average='macro')

vram_pico = torch.cuda.max_memory_allocated() / 1024**3
lat_avg_ms = (sum(latencies) / len(dataset)) * 1000

print(f"Execução concluída - Acc: {acc:.4f} | F1: {f1_macro:.4f}")
print(f"Execução concluída - Latência: {lat_avg_ms}")
print(f"Execução concluída - Memória: {vram_pico}")
