import time
import torch
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)

MODEL_PATH = "./BavaVitaLab/models/medgemma-2-E4B-it"

print("Loading processor...")

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False,
    llm_int8_enable_fp32_cpu_offload=True,
)

print("Loading model...")

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=quantization,
    dtype=torch.float16,
    device_map="auto",
    max_memory={0: "6GiB", "cpu": "20GiB"},
    local_files_only=True,
)

model.eval()

print("Model loaded.")
print("Device map:", model.hf_device_map)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Объясни, что такое сахарный диабет второго типа."
            }
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

input_length = inputs["input_ids"].shape[-1]

print("Generating response...")
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
    )

elapsed = time.perf_counter() - start
tokens = output.shape[-1] - input_length

print(processor.decode(
    output[0][input_length:],
    skip_special_tokens=True,
))

print(f"Time: {elapsed:.2f} seconds")
print(f"Tokens: {tokens}")
print(f"Speed: {tokens / elapsed:.2f} tokens/sec")