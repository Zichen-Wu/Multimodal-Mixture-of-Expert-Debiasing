import json
import os
import random
import time
from PIL import Image

random.seed(time.time())
labels = ["Positive", "Negative", "Neutral"]

def construct_data(image_id, query, response, image_path=None):
    if image_path is not None:
        image = Image.open(image_path)
        width, height = image.size
        image.close()
        return {
            "image_id": image_id,
            "image": image_path,
            "width": width,
            "height": height,
            "conversations": [
                {
                    "from": "human",
                    "value": "<image>\n" + query
                },
                {
                    "from": "gpt",
                    "value": response
                }
            ]
        }
    else:
        return {
            "image_id": image_id,
            "conversations": [
                {
                    "from": "human",
                    "value": query
                },
                {
                    "from": "gpt",
                    "value": response
                }
            ]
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

with open("moedebias/qwen2_5_vl_72b/attn_internvl2_5_4b_replace/train_category.jsonl", "r") as f:
    for i, line in enumerate(f):
        item = json.loads(line)
        image_id = item["image_id"]
        text = item["text"]
        label = item["label"]
        response = labels[label]
        image_path = f"data/mvsa-multi/raw/data/{image_id}.jpg"

        counter_text = masked_text[image_id]
        counter_image_path = f"data/mvsa-multi/qwen2_5_vl_72b_clues/masked_image_attn_internvl2_5_4b/{image_id}.jpg"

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
    with open(f'InternVL/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_internvl2_5_4b_replace/train_{debias}_counter.jsonl', 'w') as f:
        data = eval(f"label_data_{debias}_counter")
        for i, item in enumerate(data):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(f'InternVL/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_internvl2_5_4b_replace/train_{debias}.jsonl', 'w') as f:
        data = eval(f"label_data_{debias}")
        for i, item in enumerate(data):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

with open('InternVL/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_internvl2_5_4b_replace/train_all.jsonl', 'w') as f:
    for i, item in enumerate(label_data_all):
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

for split in ["valid", "test"]:
    label_data_imagedebias_strong, label_data_textdebias_strong = [], []
    label_data_all = []

    with open(f"moedebias/qwen2_5_vl_72b/attn_internvl2_5_4b_replace/{split}_category.jsonl", "r") as f:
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
        with open(f'InternVL/data/mvsa-multi/moedebias_qwen2_5_vl_72b_attn_internvl2_5_4b_replace/{split}_{debias}.jsonl', 'w') as f:
            data = eval(f"label_data_{debias}")
            for i, item in enumerate(data):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")