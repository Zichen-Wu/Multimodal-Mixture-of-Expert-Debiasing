from debias_utils import mask_text
from model_utils import load_model
import torch

import argparse
import json
import tqdm
from PIL import Image

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, choices=['qwen2vl72bint4', 'gpt'], help='The response to extract the image mask from')
    args = parser.parse_args()

    # model, processor = load_model(args.model_path)
    # model.eval()

    # with open(args.prompt_file, 'r') as f:
    #     prompt = f.read()

    new_data = []

    for split in ['train', 'valid', 'test']:

        file = 'data/mmsd2.0/{}_clues/{}_text_clues.jsonl'.format(args.source, split)

        new_data = []
        with open(file, 'r') as f:
            
            lines = f.readlines()
            for line in tqdm.tqdm(lines):
                data = json.loads(line)
                text = data['text']
                image_id = data['image_id']
                text_clues = data['clues']
                data.pop('clues')

                for method in ['replace', 'remove']:
                    text_mask = mask_text(text, text_clues, method=method)
                    data[f'masked_text_{method}'] = text_mask

                new_data.append(data)

        with open('/home/wuzichen/data/mmsd2.0/{}_clues/{}_masked_text.jsonl'.format(args.source, split), 'w') as f:
            for data in new_data:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')