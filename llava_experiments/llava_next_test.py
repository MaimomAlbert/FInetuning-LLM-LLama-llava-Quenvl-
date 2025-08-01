from transformers import pipeline
import json
pipe = pipeline("image-text-to-text", model="llava-hf/llava-v1.6-vicuna-13b-hf")
messages = [
    {
      "role": "user",
      "content": [
          {"type": "text", "text": "What does the label 15 represent? (1) lava (2) core (3) tunnel (4) ash cloud"}
        ],
    },
]

out = pipe(text=messages, max_new_tokens=20)
print(out[0]['generated_text'][-1]["content"])