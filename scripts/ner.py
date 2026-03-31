from transformers import AutoTokenizer, AutoModelForTokenClassification, BitsAndBytesConfig
from seqeval.metrics import precision_score, recall_score, f1_score
from datasets import load_dataset

from tqdm import tqdm
import numpy as np
import pandas as pd

import torch
import os

NUM_EXECUCOES = 10
BATCH_SIZE = 32        
NUM_WARMUP_STEPS = 5 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "./modelo_ner_final"
DATASET_NAME = "lener_br" 

CONFIGS = {
    "FP32": (torch.float32, None),
    "FP16": (torch.float16, None),
    "BF16": (torch.bfloat16, None),
    "BnB_8bit": (torch.float16, BitsAndBytesConfig(load_in_8bit=True)),
    "BnB_4bit": (torch.float16, BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    ))
}

dataset = load_dataset(DATASET_NAME, split="test")
tokenizer = AutoTokenizer.from_pretrained("wallacelw/ModBERTBr")
label_list = dataset.features["ner_tags"].feature.names

true_labels_global = []

for ex in dataset:
    true_labels_global.append([label_list[tag] for tag in ex["ner_tags"]])

all_runs_data = []

for metodo, (dtype, bnb_cfg) in CONFIGS.items():
    print(f"\n" + "="*60)
    print(f"AVALIANDO MÉTODO NER: {metodo}")
    print("="*60)

    for r in range(NUM_EXECUCOES):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            model = AutoModelForTokenClassification.from_pretrained(
                MODEL_PATH,
                torch_dtype=dtype,
                quantization_config=bnb_cfg,
                device_map={"": DEVICE} if bnb_cfg else None
            )
            if not bnb_cfg:
                model.to(DEVICE)
            model.eval()
        except Exception as e:
            print(f"Erro ao carregar {metodo} na execução {r+1}: {e}")
            continue

        vram_static = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0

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

        with torch.no_grad():
            for _ in range(NUM_WARMUP_STEPS):
                _ = model(**warmup_inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        all_predictions = [] 
        latencies = []       

        start_ev = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_ev   = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

        with torch.no_grad():
            for i in tqdm(range(0, len(dataset), BATCH_SIZE), desc=f"Exec {r+1} - {metodo}"):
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

        all_runs_data.append({
            "Metodo": metodo,
            "Execucao": r + 1,
            "Precision_micro": precision,
            "Recall_micro": recall,
            "F1_micro": f1_micro,
            "VRAM_Estatica_GB": vram_static,
            "VRAM_Pico_GB": vram_peak,
            "Latencia_Amostra_ms": lat_avg_ms
        })

        print(f"Execução {r+1} concluída → F1-micro: {f1_micro:.4f} | VRAM pico: {vram_peak:.2f} GB")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

df_detalhado_ner = pd.DataFrame(all_runs_data)

df_sumario_ner = df_detalhado_ner.groupby("Metodo").agg({
    "Precision_micro": ["mean", "std"],
    "Recall_micro": ["mean", "std"],
    "F1_micro": ["mean", "std"],
    "VRAM_Pico_GB": ["mean"],
    "Latencia_Amostra_ms": ["mean", "std"]
}).round(4)

df_detalhado_ner.to_csv("experimento_ner_detalhado.csv", index=False)
df_sumario_ner.to_csv("experimento_ner_sumario.csv")