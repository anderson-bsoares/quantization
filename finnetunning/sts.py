from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, get_wsd_schedule

from datasets import load_dataset
from torch.optim import AdamW

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "wallacelw/ModBERTBr"
dataset = load_dataset("nilc-nlp/assin2")

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)

def preprocess(ex):
    result = tokenizer(ex['premise'], ex['hypothesis'], truncation=True, padding='max_length', max_length=128)
    result["labels"] = [float(s) for s in ex["relatedness_score"]]

    return result

tokenized_ds = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)

args = TrainingArguments(
    output_dir="./results_sts",
    seed=42,
    data_seed=42,
    full_determinism=True,
    bf16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=4,
    lr_scheduler_type="cosine",
    max_steps=5000,
    num_train_epochs=25,
    load_best_model_at_end=True
)

optimizer = AdamW(
    model.parameters(),
    lr=2e-5,
    betas=(0.9, 0.999),
    eps=1e-6,
    weight_decay=1e-4
)

scheduler = get_wsd_schedule(
    optimizer,
    num_warmup_steps=500,
    num_stable_steps=1000,
    num_decay_steps=3500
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

    sts_path = f"{default_path}/STS"

    trainer.save_model(sts_path)
    tokenizer.save_pretrained(sts_path)