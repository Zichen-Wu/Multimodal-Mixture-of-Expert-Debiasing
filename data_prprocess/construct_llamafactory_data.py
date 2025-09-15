import json
import os
import random
import time
from PIL import Image

random.seed(time.time())
labels = ["Positive", "Negative", "Neutral"]

def construct_data(image_id, query, response, image_path=None):
    if image_path is not None:
        return {
            "image_id": image_id,
            "messages": [
                {
                    "content": "<image>\n\n" + query,
                    "role": "user"
                },
                {
                    "content": response,
                    "role": "assistant"
                }
            ],
            "images": [image_path]
        }
    else:
        return {
            "image_id": image_id,
            "messages": [
                {
                    "content": query,
                    "role": "user"
                },
                {
                    "content": response,
                    "role": "assistant"
                }
            ],
            "images": []
        }
prompt = "You are provided with an image from a tweet with the associated text: \"%s\". Is the sentiment of the tweet positive, negative, or neutral? Answer the question using a single word or phrase."
prompt_text = "You are provided with a text: \"%s\". Is the sentiment of the text positive, negative, or neutral? Answer the question using a single word or phrase."
prompt_image = "You are provided with an image. Is the sentiment of the image positive, negative, or neutral? Answer the question using a single word or phrase."

label_data_all = []
label_data_imagedebias_strong, label_data_textdebias_strong = [], []
label_data_imagedebias_strong_counter, label_data_textdebias_strong_counter = [], []

masked_text = {}
with open("qwen2_5_vl_72b_clues/clues_info.jsonl", "r") as f:
    for line in f:
        item = json.loads(line)
        image_id = item["image_id"]
        masked_text[image_id] = item["masked_text"]

with open("moedebias/qwen2_5_vl_72b/attn_qwen2vl_7b_replace/train_category.jsonl", "r") as f:
    for i, line in enumerate(f):
        item = json.loads(line)
        image_id = item["image_id"]
        text = item["text"]
        label = item["label"]
        response = labels[label]
        image_path = f"data/mvsa-multi/raw/data/{image_id}.jpg"

        counter_text = masked_text[image_id]
        counter_image_path = f"data/mvsa-multi/qwen2_5_vl_72b_clues/masked_image_attn_qwen2vl_7b/{image_id}.jpg"

        if item["should_strong_image_debias"]:
            label_data_imagedebias_strong.append(construct_data(image_id, prompt % text, response, image_path))
            image_biased_prob = item["image_biased_prob"]
            possible_counter_labels = [i for i in range(3) if i != label]
            counter_label = max(possible_counter_labels, key=lambda x: image_biased_prob[x])
            counter_response = labels[counter_label]
            label_data_imagedebias_strong_counter.append(construct_data(image_id, prompt_image, counter_response, counter_image_path))
        if item["should_strong_text_debias"]:
            label_data_textdebias_strong.append(construct_data(image_id, prompt % text, response, image_path))
            text_biased_prob = item["text_biased_prob"]
            possible_counter_labels = [i for i in range(3) if i != label]
            counter_label = max(possible_counter_labels, key=lambda x: text_biased_prob[x])
            counter_response = labels[counter_label]
            label_data_textdebias_strong_counter.append(construct_data(image_id, prompt_text % counter_text, counter_response, None))
        label_data_all.append(construct_data(image_id, prompt % text, response, image_path))

for debias in ["imagedebias_strong", "textdebias_strong"]:
    with open(f'LLaMA-Factory/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_qwen2vl_7b_replace/train_{debias}_counter.json', 'w') as f:
        data = eval(f"label_data_{debias}_counter")
        json.dump(data, f, ensure_ascii=False, indent=4)
    with open(f'LLaMA-Factory/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_qwen2vl_7b_replace/train_{debias}.json', 'w') as f:
        data = eval(f"label_data_{debias}")
        json.dump(data, f, ensure_ascii=False, indent=4)

with open('LLaMA-Factory/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_qwen2vl_7b_replace/train_all.jsonl', 'w') as f:
    json.dump(label_data_all, f, ensure_ascii=False, indent=4)

for split in ["valid", "test"]:
    label_data_imagedebias_strong, label_data_textdebias_strong = [], []
    label_data_all = []

    with open(f"moedebias/qwen2_5_vl_72b/attn_qwen2vl_7b_replace/{split}_category.jsonl", "r") as f:
        for i, line in enumerate(f):
            item = json.loads(line)
            image_id = item["image_id"]
            text = item["text"]
            label = item["label"]
            response = labels[label]
            image_path = f"data/mvsa-multi/raw/data/{image_id}.jpg"

            if item["should_strong_image_debias"]:
                label_data_imagedebias_strong.append(construct_data(image_id, prompt % text, response, image_path))
            if item["should_strong_text_debias"]:
                label_data_textdebias_strong.append(construct_data(image_id, prompt % text, response, image_path))
            label_data_all.append(construct_data(image_id, prompt % text, response, image_path))

    for debias in ["imagedebias_strong", "textdebias_strong", "all"]:
        with open(f'LLaMA-Factory/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_qwen2vl_7b_replace/{split}_{debias}.jsonl', 'w') as f:
            data = eval(f"label_data_{debias}")
            json.dump(data, f, ensure_ascii=False, indent=4)