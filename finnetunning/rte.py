from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, get_wsd_schedule

from datasets import load_dataset
from torch.optim import AdamW

import torch

model_name = "wallacelw/ModBERTBr"
dataset = load_dataset("nilc-nlp/assin2")

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

def preprocess_rte(ex):
    result = tokenizer(ex['premise'], ex['hypothesis'], truncation=True, padding='max_length', max_length=128)
    result["labels"] = [int(l) for l in ex["entailment_judgment"]]

    return result

tokenized_ds = dataset.map(preprocess_rte, batched=True, remove_columns=dataset["train"].column_names)

args = TrainingArguments(
    output_dir="./results_rte",
    bf16=True,
    seed=42,
    data_seed=42,
    full_determinism=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=4,
    lr_scheduler_type="linear",
    max_steps=10000,
    num_train_epochs=50,
    load_best_model_at_end=True
)

optimizer = AdamW(
    model.parameters(),
    lr=1e-5,
    betas=(0.9, 0.999),
    eps=1e-6,
    weight_decay=1e-4
)

scheduler = get_wsd_schedule(
    optimizer,
    num_warmup_steps=0,
    num_stable_steps=0,
    num_decay_steps=10000
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["validation"],
    optimizers=(optimizer, scheduler),
)

def train():
    trainer.train()

    rte_path = f"{default_path}/RTE"

    trainer.save_model(rte_path)
    tokenizer.save_pretrained(rte_path)