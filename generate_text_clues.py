from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from vision_process import process_vision_info
import torch

import argparse
import json
import tqdm
from PIL import Image

def load_model(model_path):
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)

    return model, processor

def generate_vqa_response(model, processor, text, image_path, args):

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path
                },
                {
                    "type": "text",
                    "text": text
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to("cuda")

    generated_ids = model.generate(
        **inputs,
        do_sample=True if args.temperature > 0 else False,
        temperature=args.temperature,
        top_p=args.top_p,
        num_beams=args.num_beams,
        # no_repeat_ngram_size=3,
        max_new_tokens=256,
        use_cache=True
    )
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    return output_text

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=5)
    args = parser.parse_args()

    model, processor = load_model(args.model_path)
    model.to("cuda")

    prompt_gen_text_clues = "You are provided with an image from a tweet with the associated text: \"%s\". Please identify the clues in the text that suggest the sentiment or emotion of the tweet, which can be used to infer whether the tweet is sarcastic or not. Output a list of words or phrases. If there are no clues, output an empty list."

    out_f = open('text_clues.jsonl', 'w', encoding='utf-8')

    valid_test_data = {}
    with open('msti/data.json', 'r') as f:
        data = json.load(f)
        for image_id, item in data.items():
            if item["split"] == "valid" or item["split"] == "test":
                valid_test_data[image_id] = item

    for image_id, item in tqdm.tqdm(valid_test_data.items()):

        text = item["text"]
        image_path = "data/ms_image/" + image_id + ".jpg"
        image = Image.open(image_path).convert("RGB")

        user_prompt = prompt_gen_text_clues % text
        output_text = generate_vqa_response(model, processor, user_prompt, image_path, args)

        out_f.write(json.dumps({
            "image_id": image_id,
            "split": item["split"],
            "text": text,
            "image_clues": output_text
        }) + '\n')
    
    out_f.close()
