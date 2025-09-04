from transformers import pipeline
import torch

torch.cuda.empty_cache()

pipeline = pipeline(task="text-generation", model="Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16, device_map="auto")
response = pipeline("What is the capital of France?")
#[{'generated_text': 'the secret to baking a really good cake is 1) to use the right ingredients and 2) to follow the recipe exactly. the recipe for the cake is as follows: 1 cup of sugar, 1 cup of flour, 1 cup of milk, 1 cup of butter, 1 cup of eggs, 1 cup of chocolate chips. if you want to make 2 cakes, how much sugar do you need? To make 2 cakes, you will need 2 cups of sugar.'}]
print(response[0])