from model_utils import load_model, format_input, get_prob, create_verbalizer, generate, format_input_internvl

import torch
import json
import argparse
from tqdm import tqdm
from PIL import Image
import os
import numpy as np

def parse_by_comma(value):
    return value.split(',')

# def infer_prob(model, verbalizer, processor, prompt, image_path):
#     inputs = format_input_internvl(processor, prompt, image_path, enable_vllm=True)
#     output_text, candidates = generate(args, model, processor, inputs, enable_vllm=True)
#     print(inputs["prompt"])
#     print(output_text, candidates)
#     probs = convert_vllm_output_to_prob(output_text, candidates, verbalizer)
#     return probs

def infer_prob(model, processor, prompt, image_path):
    inputs = format_input(processor, prompt, image_path, enable_vllm=True)
    output_text, candidates = generate(args, model, processor, inputs, enable_vllm=True)
    probs = convert_vllm_output_to_prob(output_text, candidates)
    return probs

def convert_vllm_output_to_prob(output_text, candidates):
    logprobs = [0, 0]
    for c in candidates.keys():
        if "n" in c.lower() or "false" in c.lower():
            logprobs[0] += np.exp(candidates[c])
        elif "y" in c.lower() or "true" in c.lower():
            logprobs[1] += np.exp(candidates[c])
    return logprobs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Infer a model on biased prompts')
    parser.add_argument('--model_path', type=str, default='/home/LLMs/Qwen/Qwen2-VL-7B-Instruct', help='The model to load')
    parser.add_argument('--source', type=str)
    parser.add_argument('--image_bias_method', type=parse_by_comma, default=['attn_72bint4', 'attn_7b', 'bbox', 'attn_internvl2_4b'])
    parser.add_argument('--text_bias_method', type=parse_by_comma, default=['replace', 'remove'])
    parser.add_argument('--output_suffix', type=str, default='')
    parser.add_argument('--enable_vllm', action='store_true', help='Enable VLLM')
    parser.add_argument('--logprobs', type=int, default=20, help='The number of logprobs to output')
    parser.add_argument('--temperature', type=float, default=0.0, help='The temperature to use for sampling')
    parser.add_argument('--top_p', type=float, default=1.0, help='The nucleus sampling probability')
    parser.add_argument('--splits', type=parse_by_comma, default=['train', 'val', 'test'], help='The splits to evaluate on')

    args = parser.parse_args()
    print(args.model_path)
    model, processor = load_model(args.model_path, flash_attn=True, enable_vllm=args.enable_vllm)

    prompt = "You are provided with an image from a tweet with the associated text: \"%s\". Is the image-text pair sarcastic?\nAnswer the question using a single word or phrase."
    prompt_text = "You are provided with a text: \"%s\" from a tweet. Is the text sarcastic?\nAnswer the question using a single word or phrase."
    prompt_image = "You are provided with an image from a tweet. Is the image sarcastic?\nAnswer the question using a single word or phrase"
    # with open('../prompt/gen_prediction_image_verbalizer.txt') as f:
    #     prompt_image = f.read()
    # with open('../prompt/gen_prediction_text_verbalizer.txt') as f:
    #     prompt_text = f.read()
    # with open('../prompt/gen_prediction_verbalizer.txt') as f:
    #     prompt = f.read()

    for split in args.splits:

        if os.path.exists('data/mmsd2.0/{}_clues/{}_biased_prob{}.jsonl'.format(args.source, split, args.output_suffix)):
            saved_data = []
            with open('data/mmsd2.0/{}_clues/{}_biased_prob{}.jsonl'.format(args.source, split, args.output_suffix), 'r') as f:
                for line in f:
                    saved_data.append(json.loads(line))
        else:
            saved_data = []

        with open('data/mmsd2.0/{}_clues/{}_masked_text.jsonl'.format(args.source, split), 'r') as f:
            data = [json.loads(line) for line in f]
            results = []
            for i in tqdm(range(len(data))):
                item = data[i]
                image_id, text = item['image_id'], item['text']
                if image_id == 820049652284170240:
                    continue
                if saved_data and saved_data[i]['image_id'] == image_id:
                    res_item = saved_data[i]
                else:
                    res_item = {"image_id": image_id, "text": text}
                
                # pure image, pure text
                origin_image_path = 'data/ms_image/{}.jpg'.format(image_id)
                prob = infer_prob(model, processor, prompt % text, [origin_image_path])
                res_item["prob"] = prob

                # biased image
                for image_bias_method in args.image_bias_method:
                    masked_image_path = 'data/mmsd2.0/{}_clues/masked_image_{}/{}.jpg'.format(args.source, image_bias_method, image_id)
                    prob = infer_prob(model, processor, prompt_image, [masked_image_path])
                    res_item["image_bias_{}".format(image_bias_method)] = prob

                for text_bias_method in args.text_bias_method:
                    masked_text = item['masked_text_{}'.format(text_bias_method)]
                    prob = infer_prob(model, processor, prompt_text % masked_text, None)
                    res_item["text_bias_{}".format(text_bias_method)] = prob

                results.append(res_item)

            with open('data/mmsd2.0/{}_clues/{}_biased_prob{}.jsonl'.format(args.source, split, args.output_suffix), 'w') as f:
                for item in results:
                    f.write(json.dumps(item) + '\n')
