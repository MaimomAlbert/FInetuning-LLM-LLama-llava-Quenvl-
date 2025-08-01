import torch
import PIL
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

from transformers.image_utils import load_image
import pandas as pd
from tqdm import tqdm
import json
import os
from typing import List
from smol_experiments.prompts import text_instruction_2


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Huggingface Model Id
MODEL_ID = "liuhaotian/llava-v1.5-7b"

# Initialize processor and model
model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf")
processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.to(DEVICE)


def get_response(
        text: str,
        image: PIL.Image,
        instruction:str = """
        Given the following text and image, determine whether it is sarcastic or not by providing a label and a brief reasoning.
        Apply your worldly knowledge, pop culture familiarity, and understanding of basic human behaviours to give the best possible answers.
        
        Stick strictly to the following output format:
        Label: SARCASTIC or NOT SARCASTIC
        Reasoning: your comprehensive reasoning here
        """
        ):
    # Create input messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image"},
                {"type": "text", "text": f"Text: {text}"}
            ]
        },
    ]
    if image == None:
        images = None
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "text", "text": f"Text: {text}"}
                ]
            },
        ]
    elif text == None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image"}
                ]
            },
        ]
        images = [image]
    else:
        images = [image]

    # Prepare inputs
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=images, return_tensors="pt")
    inputs = inputs.to(DEVICE, dtype = torch.bfloat16)
    # Generate outputs
    generated_ids = model.generate(**inputs, max_new_tokens=1000)
    generated_texts = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )
    return generated_texts[0].split("Assistant: ")[-1].strip()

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
        vlm_label,
        modal, 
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
        "submissionId": str(sample['submissionId']),
        "utterance": str(sample['utterance']),
        "text_sarcasm": str(sample['text_sarcasm']),
        "image_sarcasm": str(sample['image_sarcasm']),
        "multimodal_sarcasm": str(sample['multimodal_sarcasm']),
        "gemini-flash-text-label": str(sample['gemini-flash-text-label']),
        "gpt-4o-mini-text-label": str(sample['gpt-4o-mini-text-label']),
        "gpt-4o-mini-image-label": str(sample['gpt-4o-mini-image-label']),
        "gemini-flash-image-label": str(sample['gemini-flash-image-label']),
        "gemini-flash-mm-label": str(sample['gemini-flash-mm-label']),
        "gpt-4o-mini-mm-label": str(sample['gpt-4o-mini-mm-label']),
        f"smol-ft-{modal}-label": str(vlm_label)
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

def parseResponse(response: str):
    if "Label:" and "Reasoning:" in response:
        label = response.split("Reasoning:")[0].split("Label: ")[-1].strip()
        reasoning = response.split("Reasoning: ")[-1].strip()
    else:
        label = "0"
        reasoning = "failed vlm output"
    return label, reasoning

# vlm_labels = ['a', 'b', 'a']
def most_frequent_label(vlm_labels: List[str]):
    count = {}
    for label in vlm_labels:
        count[label] = count.get(label, 0) + 1
    return max(count, key=count.get)

if __name__ == "__main__":
    img_dir = "/home/gpuuser3/sinngam_albert/reddit_data_annotation/data/images"
    df = pd.read_csv("/home/gpuuser3/sinngam_albert/vlm_finetuning/data/human_gpt_gemini.csv")

    # start = get_last_index(file_path="/home/gpuuser3/sinngam_albert/reddit_data_annotation/track.txt")
    # for i in tqdm(range(start, len(df)), desc= "Processing samples..."):
    #     sample = df.loc[i]

    #     # Pick the most frequent label in 5 iterations
    #     vlm_labels = []
    #     for x in range(0,1):
    #         response = get_response(
    #             text = sample['utterance'],
    #             image = None,
    #             instruction=text_instruction_2
    #         )
    #         v_label, v_reasoning = parseResponse(response)

    #         vlm_labels.append(v_label)
    #     vlm_label = most_frequent_label(vlm_labels)
        
    
    #     append_to_json_output(
    #         sample = sample,
    #         vlm_label=convert_text_to_label(vlm_label),
    #         modal = "text",
    #         output_file="/home/gpuuser3/sinngam_albert/reddit_data_annotation/output_2.json"
    #     )
    #     update_last_index(i, file_path="/home/gpuuser3/sinngam_albert/reddit_data_annotation/track.txt")

    sample = df.loc[130]
    response = get_response(
        text = "I just love being stuck in traffic.",
        image = None,
        instruction=text_instruction_2
    )
    print(response)

