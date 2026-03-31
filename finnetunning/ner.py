from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, get_wsd_schedule, DataCollatorForTokenClassification

from datasets import load_dataset
from torch.optim import AdamW

import torch

model_name = "wallacelw/ModBERTBr"
dataset_lener = load_dataset("peluz/lener_br")

tokenizer = AutoTokenizer.from_pretrained(model_name)

label_list = dataset_lener["train"].features["ner_tags"].feature.names

model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(label_list))

def tokenize_and_align_labels(examples):

    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=512
    )

    labels = []

    for i, label in enumerate(examples["ner_tags"]):

        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:

            if word_idx is None:
                label_ids.append(-100)

            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])

            else:
                label_ids.append(-100)

            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels

    return tokenized_inputs

tokenized_ds = dataset_lener.map(tokenize_and_align_labels, batched=True, remove_columns=dataset_lener["train"].column_names)

args = TrainingArguments(
    output_dir="./results_ner",
    bf16=True,
    seed=42,
    data_seed=42,
    full_determinism=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=4,
    lr_scheduler_type="cosine",
    max_steps=3000,
    num_train_epochs=13,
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
    num_warmup_steps=300,
    num_stable_steps=900,
    num_decay_steps=1800
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["validation"],
    data_collator=DataCollatorForTokenClassification(tokenizer),
    optimizers=(optimizer, scheduler),
)

def train():
    trainer.train()

    ner_path = f"{default_path}/NER"

    trainer.save_model(ner_path)
    tokenizer.save_pretrained(ner_path)