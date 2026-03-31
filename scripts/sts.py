from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from scipy.stats import pearsonr, spearmanr
from datasets import load_dataset

import numpy as np
import pandas as pd

import torch
import os

NUM_EXECUCOES = 10
BATCH_SIZE = 64
NUM_WARMUP_STEPS = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "./modelo_sts_final"
DATASET_NAME = "nilc-nlp/assin2"

CONFIGS = {
    "FP32": (torch.float32, None),
    "FP16": (torch.float16, None),
    "BF16": (torch.bfloat16, None),
    "BnB_8bit": (torch.bfloat16, BitsAndBytesConfig(load_in_8bit=True)),
    "BnB_4bit": (torch.bfloat16, BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
}

dataset = load_dataset(DATASET_NAME, split="test")
tokenizer = AutoTokenizer.from_pretrained("wallacelw/ModBERTBr")
true_scores = np.array(dataset["relatedness_score"])

all_runs_data = []

for metodo, (dtype, bnb_cfg) in CONFIGS.items():
    for r in range(NUM_EXECUCOES):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_PATH, 
                dtype=dtype, 
                quantization_config=bnb_cfg,
                device_map={"": DEVICE} if bnb_cfg else None
            )
            if not bnb_cfg: model.to(DEVICE)
            model.eval()
        except Exception as e:
            print(f"Erro ao carregar {metodo}: {e}")
            continue

        vram_static = torch.cuda.memory_allocated() / 1024**3

        warmup_batch = dataset[:BATCH_SIZE]
        w_inputs = tokenizer(warmup_batch['premise'], warmup_batch['hypothesis'], 
                             padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            for _ in range(NUM_WARMUP_STEPS): _ = model(**w_inputs)
            torch.cuda.synchronize()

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
                
                batch_preds = outputs.logits.squeeze().detach().cpu().float().numpy()
                if np.isscalar(batch_preds):
                    predictions.append(batch_preds)
                else:
                    predictions.extend(batch_preds)

        predictions = np.array(predictions)
        p_corr, _ = pearsonr(predictions, true_scores)
        s_corr, _ = spearmanr(predictions, true_scores)
        mse = np.mean((predictions - true_scores)**2) 
        
        vram_pico = torch.cuda.max_memory_allocated() / 1024**3
        lat_avg_ms = (sum(latencies) / len(dataset)) * 1000

        all_runs_data.append({
            "Metodo": metodo,
            "Execucao": r + 1,
            "Pearson": p_corr,
            "Spearman": s_corr,
            "MSE": mse,
            "VRAM_Estatica_GB": vram_static,
            "VRAM_Pico_GB": vram_pico,
            "Latencia_Amostra_ms": lat_avg_ms
        })
        
        print(f"Execução {r+1} concluída - Pearson: {p_corr:.4f} | MSE: {mse:.4f}")

        del model 

df_detalhado = pd.DataFrame(all_runs_data)

df_sumario = df_detalhado.groupby("Metodo").agg({
    "Pearson": ["mean", "std"],
    "Spearman": ["mean", "std"],
    "MSE": ["mean", "std"],
    "VRAM_Pico_GB": ["mean"],
    "Latencia_Amostra_ms": ["mean", "std"]
})

df_detalhado.to_csv("experimento_detalhado_completo.csv", index=False)
df_sumario.to_csv("experimento_sumario_artigo.csv")