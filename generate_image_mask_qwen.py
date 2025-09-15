from debias_utils import get_image_attention, refine_mask, merge_to_origin_image, merge, get_resized_size, convert_attention_to_mask
from model_utils import load_model
import torch
import argparse
import json
import tqdm
from PIL import Image
import numpy as np
import os

def parse_comma(s):
    return [int(i) for i in s.split(',')]

def create_natural_mask_given_image_coords(image_coords, image):
    
    image = Image.open(image)
    mask = Image.new("L", image.size, 255)  
    for coord in image_coords:

        if isinstance(coord, list):
            x1, y1, x2, y2 = coord
            mask.paste((0), (x1, y1, x2, y2))
        else:
            print(coord)
            raise ValueError("Invalid coord type")
    
    blended_image = merge(mask, image, 0)
    return blended_image

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/home/LLMs/Qwen/Qwen2-VL-7B-Instruct', help='The model to load')
    parser.add_argument('--prompt_file', type=str, default='The', help='The prompt to start generation with')
    parser.add_argument('--source', type=str, choices=['qwen2_5_vl_72b', 'gpt4o'], help='The response to extract the image mask from')
    parser.add_argument('--output_dir', type=str, default='The', help='The output directory to save the generated masks')
    args = parser.parse_args()

    model, processor = load_model(args.model_path)
    model.eval()

    merge_size = processor.image_processor.merge_size
    
    image_start_id = processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
    image_end_id = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
    message_start_id = processor.tokenizer.convert_tokens_to_ids('<|im_start|>')
    message_end_id = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')

    with open(args.prompt_file, 'r') as f:
        prompt = f.read()

    file = 'data/mvsa-multi/{}_clues/clues_info.jsonl'.format(args.source)
    # with open(file, 'r') as f:
    #     lines = f.readlines()
    #     for line in tqdm.tqdm(lines):
    #         data = json.loads(line)
    #         image_id = data['image_id']
    #         text = data['text']
    #         image_path = data['image']
    #         image_analysis = data["image_clue"]
        
    #         if "%s" in prompt:
    #             user_prompt = prompt % text
        

    #         attention_list, (resized_height, resized_width) = get_image_attention(prompt, image_analysis, image_path, model, processor, image_start_id, image_end_id, message_start_id, message_end_id, layer_ids=[i for i in range(model.config.num_hidden_layers)])

    #         attention_list = [attention_list[i].to('cpu').detach() for i in range(len(attention_list))]
    #         attentions = torch.stack(attention_list, dim=0)
    #         torch.save(attentions, '{}/{}.pt'.format(args.output_dir, image_id))

    if not os.path.exists(f"data/mvsa-multi/{args.source}_clues/masked_image_attn_qwen2vl_7b"):
        os.makedirs(f"data/mvsa-multi/{args.source}_clues/masked_image_attn_qwen2vl_7b")
    with open(file, 'r') as f:
        lines = f.readlines()
    for line in tqdm.tqdm(lines):
        data = json.loads(line)
        image_id = data['image_id']
        image_path = data['image']
        image_analysis = data["image_clue"]
        
        image = Image.open(image_path)
        resized_height, resized_width = get_resized_size(image_path, processor)
        attentions = torch.load('data/mvsa-multi/{}_clues/image_attn_qwen2vl_7b/{}.pt'.format(args.source, image_id))

        focus = attentions[-4:-1].mean(dim=0)
        attention_mask = convert_attention_to_mask([focus])

        width_n_patches = resized_width // merge_size
        height_n_patches = resized_height // merge_size

        attention_mask = attention_mask.float()
        attention_mask = attention_mask.reshape(height_n_patches, width_n_patches)
        attention_mask = refine_mask(attention_mask, kernel_size=5, enhance_coe=5)

        merged_image = merge_to_origin_image(image, attention_mask)
        merged_image.save('data/mvsa-multi/{}_clues/masked_image_attn_qwen2vl_7b/{}.jpg'.format(args.source, image_id))