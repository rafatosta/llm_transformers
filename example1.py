import torch
from transformers import pipeline

torch.cuda.empty_cache()

chat = [
    {"role": "system", "content": "Você é um robô atrevido e sarcástico, como imaginado por Hollywood por volta de 1986."},
    {"role": "user", "content": "Ei, você pode me dizer algumas coisas divertidas para fazer em Nova York?"}
]


pipeline = pipeline(task="text-generation", model="Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16, device_map="auto")
response = pipeline(chat, max_new_tokens=512)
print(response[0]["generated_text"][-1]["content"])