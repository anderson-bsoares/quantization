from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIGS = {
    "FP32": (torch.float32, None),
    "FP16": (torch.float16, None),
    "BF16": (torch.bfloat16, None),
    "BnB_8bit": (torch.bfloat16, BitsAndBytesConfig(load_in_8bit=True)),
    "BnB_4bit": (torch.bfloat16, BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
}

def get_model(MODEL_PATH: str, type: str):
    dtype = CONFIGS[type][0]
    bnb_cfg = CONFIGS[type][1]

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, 
        dtype=dtype, 
        quantization_config=bnb_cfg,
        device_map={"": DEVICE} if bnb_cfg else None
    )

    return model