# Llama -> Gemini flash(Parser) -> JSON output

import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
import pandas as pd
from tqdm import tqdm
import json
import os
from typing import List
from prompts import mm_instruction

# Huggingface Model Id
model_id = "meta-llama/Llama-3.2-11B-Vision-Instruct"
model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_id)

# Define llava, gemini helper functions
def get_llama_response(
        text: str,
        image_path: str,
        instruction:str
        ):
    """
        text(str): Utterance accompanying the image
        image_path(str): URL of the image
        instruction(str): User instruction to the model
    """
    # Create input messages
    if image_path == None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": text}
                ]
            },
        ]
    elif text == None:
        image = Image.open(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image"}
                ]
            },
        ]
    else:
        image = Image.open(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": text},
                    {"type": "image", "url": image_path}
                ]
            },
        ]

    # Prepare inputs
    input_text = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )
    inputs = processor(image, input_text, add_special_tokens=False,return_tensors="pt").to(model.device)

    # Generate outputs
    output = model.generate(**inputs, max_new_tokens=1000)
    return processor.decode(output[0])

def get_llava_next_response(
        text: str,
        image_path: str,
        instruction:str
        ):
    """
        text(str): Utterance accompanying the image
        image_path(str): URL of the image
        instruction(str): User instruction to the model
    """
    # Create input messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "text", "text": text},
                {"type": "image", "url": image_path}
            ]
        },
    ]
    if image_path == None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": text}
                ]
            },
        ]
    elif text == None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image", "url": image_path}
                ]
            },
        ]
    out = pipe(text=messages, max_new_tokens=1000)
    return out[0]['generated_text'][-1]["content"]

def get_gemini_response(input_text: str):
    """This will be used to parse llava outputs. Gemini flash can produce structured outputs."""
    from google import genai
    from pydantic import BaseModel
    import enum
    client = genai.Client(api_key = "AIzaSyAHv1eLQ6_q6i5I4hN7LeU0OgJCMSGE3P0")
    
    class Label(enum.Enum):
        SARCASTIC = 'SARCASTIC'
        NOT_SARCASTIC = 'NOT SARCASTIC'

    class SarcasmAssessment(BaseModel):
        label: Label
        reasoning: str
    parsing_prompt = f"""
    ## TASK
    Extract "label" and the corresponding "reasoning" from the following description.

    ## Description:
    {input_text}
    """
    response = client.models.generate_content(
        model = 'gemini-2.0-flash',
        contents = parsing_prompt,
        config = {
            'response_mime_type': 'application/json',
            'response_schema': list[SarcasmAssessment]
        }
    )
    return response.text


# Helper functions
def convert_label_to_text(label):
    if label == 0:
        return "NOT SARCASTIC"
    else:
        return "SARCASTIC"

def convert_text_to_label(text):
    if text == "NOT SARCASTIC":
        return 0
    else:
        return 1
    
def append_to_json_output(
        sample, 
        mm_label,
        mm_reasoning,
        text_label,
        text_reasoning,
        image_label,
        image_reasoning,
        output_file="output.json"):
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            try:
                cur_samples = json.load(f)
            except json.JSONDecodeError:
                cur_samples = []
    else:
        cur_samples = []

    new_sample = {
        "image_id": str(sample['image_id']),
        "text": str(sample['text']),
        "llava-mm-label": str(mm_label),
        "llava-mm-reasoning": str(mm_reasoning),
        "llava-text-label": str(text_label),
        "llava-text-reasoning": str(text_reasoning),
        "llava-image-label": str(image_label),
        "llava-image-reasoning": str(image_reasoning),
    }

    cur_samples.append(new_sample)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(cur_samples, f, ensure_ascii=False, indent=4)

def get_last_index(file_path="track.txt"):
    if not os.path.exists(file_path):
        return 0
    
    with open(file_path, "r", encoding="utf-8") as f:
        index = f.read().strip()

    return int(index) if index.isdigit() else 0
def update_last_index(index, file_path="track.txt"):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(index))

def parse_response(gemini_response: str):
    import json
    data = json.loads(gemini_response)
    label = str(data[0].get("label", 0))
    reasoning = str(data[0].get("reasoning", "Not Applicable"))

    return label, reasoning

# vlm_labels = ['a', 'b', 'a'] -> 'a'
def most_frequent_label(vlm_labels: List[str]):
    count = {}
    for label in vlm_labels:
        count[label] = count.get(label, 0) + 1
    return max(count, key=count.get)


if __name__ == "__main__":
    # img_dir = "/home/gpuuser3/sinngam_albert/datasets/osint/images"
    # df = pd.read_csv("/home/gpuuser3/sinngam_albert/datasets/osint/samples/vlm_annotation_test.csv")

    # start = get_last_index(file_path="/home/gpuuser3/sinngam_albert/llava_experiments/track.txt")
    # for i in tqdm(range(start, len(df)), desc= "Processing samples..."):
    #     sample = df.loc[i]

    #     # Pick the most frequent label in n iterations
    #     multimodal_response = get_llama_response(
    #                         text = f"Text: {sample['text']}",
    #                         image_path = f"{img_dir}/{sample['image_id']}.png",
    #                         instruction=mm_instruction
    #                     )
    #     # image_response = get_llama_response(
    #     #                     text = None,
    #     #                     image_path = f"{img_dir}/{sample['image_id']}.png",
    #     #                     instruction=mm_instruction
    #     #                 )
    #     # text_response = get_llama_response(
    #     #                     text = f"Text: {sample['text']}",
    #     #                     image_path = None,
    #     #                     instruction=mm_instruction
    #     #                 )
        
    #     multimodal_label, multimodal_reasoning = parse_response(get_gemini_response(multimodal_response))
    #     # image_label, image_reasoning = parse_response(get_gemini_response(image_response))
    #     # text_label, text_reasoning = parse_response(get_gemini_response(text_response))
    #     image_label, image_reasoning = "NOT SARCASTIC", "Not Applicable"
    #     text_label, text_reasoning = "NOT SARCASTIC", "Not Applicable"
    
    #     append_to_json_output(
    #         sample = sample,
    #         mm_label=convert_text_to_label(multimodal_label),
    #         mm_reasoning = multimodal_reasoning,
    #         text_label=convert_text_to_label(text_label),
    #         text_reasoning=text_reasoning,
    #         image_label=convert_text_to_label(image_label),
    #         image_reasoning=image_reasoning,
    #         output_file="/home/gpuuser3/sinngam_albert/llava_experiments/output.json"
    #     )
    #     update_last_index(i, file_path="/home/gpuuser3/sinngam_albert/llava_experiments/track.txt")

    ## Test
    llava_response = get_llama_response(
                        text = "you... gave credit? what a rare sight",
                        image_path = None,
                        instruction=mm_instruction
                    )
    gemini_response = get_gemini_response(input_text=llava_response)

    label, reasoning = parse_response(gemini_response)

    print("### Llama:")
    print(llava_response)
    print("### Gemini:")
    print(gemini_response)
    print("### After parsing...")
    print(f"Label: {label}\nReasoning: {reasoning}")



