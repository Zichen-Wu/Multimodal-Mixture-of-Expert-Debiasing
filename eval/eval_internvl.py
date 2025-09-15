import argparse
import itertools
import json
import os
import random
import subprocess
import time
from functools import partial
from typing import Optional
import sys
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append("InternVL/internvl_chat")

from internvl.model import load_model_and_tokenizer
from internvl.train.dataset import build_transform, dynamic_preprocess

ds_collections = {
    "moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace_v3_imagedebias": {
        "valid_ID": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_imagedebias_strong.jsonl",
        "valid_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_all.jsonl",
        "test_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/test_all.jsonl"
    },
    "moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace_v3_textdebias": {
        "valid_ID": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_textdebias_strong.jsonl",
        "valid_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_all.jsonl",
        "test_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/test_all.jsonl"
    },
    "moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace_v3_1_imagedebias": {
        "valid_ID": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_imagedebias_strong.jsonl",
        "valid_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_all.jsonl",
        "test_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/test_all.jsonl"
    },
    "moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace_v3_1_textdebias": {
        "valid_ID": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_textdebias_strong.jsonl",
        "valid_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_all.jsonl",
        "test_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/test_all.jsonl"
    },
    "moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace_v3_1_doubledebias": {
        # "valid_ID": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_textdebias_strong.jsonl",
        "valid_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/valid_all.jsonl",
        "test_all": "InternVL/data/mmsd2.0/moedebias_qwen2vl72bint4_attn_internvl2_5_4b_replace/test_all.jsonl"
    },
    "vanilla": {
        "valid": "InternVL/data/mmsd2.0/valid.jsonl",
        "test": "InternVL/data/mmsd2.0/test.jsonl"
    }
}

def evaluate_result(entries):
    gold, pred = [], []
    for elem in entries:
        if elem['annotation'] == 'Yes':
            gold.append(1)
        elif elem['annotation'] == 'No':
            gold.append(0)

        if 'yes' in elem['answer'] or 'Yes' in elem['answer']:
            pred.append(1)
        elif 'no' in elem['answer'] or 'No' in elem['answer']:
            pred.append(0)
        else:
            print(f'Invalid answer: {elem["answer"]}')
    
    assert len(gold) == len(pred)
    tp = sum([1 for g, p in zip(gold, pred) if g == 1 and p == 1])
    tn = sum([1 for g, p in zip(gold, pred) if g == 0 and p == 0])
    fp = sum([1 for g, p in zip(gold, pred) if g == 0 and p == 1])
    fn = sum([1 for g, p in zip(gold, pred) if g == 1 and p == 0])

    acc = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    return acc, precision, recall, f1


def collate_fn(batches, tokenizer):
    pixel_values = torch.cat([_['pixel_values'] for _ in batches], dim=0)
    questions = [_['question'] for _ in batches]
    question_ids = [_['question_id'] for _ in batches]
    annotations = [_['annotation'] for _ in batches]

    return pixel_values, questions, question_ids, annotations

class VQADataset(torch.utils.data.Dataset):

    def __init__(self, dataset, input_size=224, dynamic_image_size=False,
                 use_thumbnail=False, max_num=6):
        self.dataset = open(dataset).readlines()
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.transform = build_transform(is_train=False, input_size=input_size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = json.loads(self.dataset[idx].strip())
        image, question, question_id, annotation = data['image'], data[
            'conversations'][0]['value'], data['image_id'], data['conversations'][1]['value']

        image = Image.open(image).convert('RGB')
        if self.dynamic_image_size:
            images = dynamic_preprocess(image, image_size=self.input_size,
                                        use_thumbnail=self.use_thumbnail,
                                        max_num=self.max_num)
        else:
            images = [image]
        pixel_values = [self.transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        return {
            'question_id': question_id,
            'question': question,
            'pixel_values': pixel_values,
            'annotation': annotation
        }

class InferenceSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, size):
        self._size = int(size)
        assert size > 0
        self._rank = torch.distributed.get_rank()
        self._world_size = torch.distributed.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]

        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[:rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)

def post_process(response):
    response = response.strip().split('.')[0].split(
        ',')[0].split('!')[0].lower()
    if 'is ' in response:
        response = response.split('is ')[1]
    if 'are ' in response:
        response = response.split('are ')[1]
    if 'a ' in response:
        response = response.split('a ')[1]
    if 'an ' in response:
        response = response.split('an ')[1]
    if 'the ' in response:
        response = response.split('the ')[1]
    if ' of' in response:
        response = response.split(' of')[0]
    response = response.strip()
    return response

def evaluate_chat_model(args):
    random.seed(args.seed)

    summaries = []

    for ds_name in args.datasets:
        for split in ds_collections[ds_name]:
            dataset = VQADataset(
                dataset=ds_collections[ds_name][split],
                input_size=image_size,
                dynamic_image_size=args.dynamic,
                use_thumbnail=use_thumbnail,
                max_num=args.max_num
            )
            dataloader = torch.utils.data.DataLoader(
                dataset=dataset,
                sampler=InferenceSampler(len(dataset)),
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
                collate_fn=partial(collate_fn, tokenizer=tokenizer),
            )

            outputs = []
            for _, (pixel_values, questions, question_ids, annotations) in tqdm(enumerate(dataloader)):
                pixel_values = pixel_values.to(torch.bfloat16).cuda()
                generation_config = dict(
                    num_beams=args.num_beams,
                    max_new_tokens=10,
                    min_new_tokens=1,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                )
                pred, topk_prob_list = model.chat(
                    tokenizer=tokenizer,
                    pixel_values=pixel_values,
                    question=questions[0],
                    generation_config=generation_config,
                    verbose=True,
                    return_probs=True,
                    topk_probs=args.topk_probs
                )
                answers = [pred]
                topk_probs = [topk_prob_list]

                for question, question_id, answer, annotation, topk_prob_list in zip(questions, question_ids, answers, annotations, topk_probs):
                    outputs.append({
                        'question': question,
                        'questionId': question_id,
                        'answer': answer,
                        'annotation': annotation,
                        'topk_probs': topk_prob_list
                    })
                
            torch.distributed.barrier()

            world_size = torch.distributed.get_world_size()
            merged_outputs = [None for _ in range(world_size)]
            torch.distributed.all_gather_object(merged_outputs, json.dumps(outputs))

            merged_outputs = [json.loads(_) for _ in merged_outputs]
            merged_outputs = [_ for _ in itertools.chain.from_iterable(merged_outputs)]

            if torch.distributed.get_rank() == 0:
                print(f'Evaluating {ds_name} {split}...')
                time_prefix = time.strftime('%y%m%d%H%M%S', time.localtime())
                results_file = f'{ds_name}_{split}_{time_prefix}.jsonl'
                results_file = os.path.join(args.out_dir, results_file)
                with open(results_file, 'w') as f:
                    for output in merged_outputs:
                        f.write(json.dumps(output) + '\n')
                print('Results saved to {}'.format(results_file))

                acc, precision, recall, f1 = evaluate_result(merged_outputs)

                summaries.append({
                    "checkpoint": args.checkpoint,
                    "dataset": ds_name,
                    "split": split,
                    "accuracy": acc,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1
                })
            
            torch.distributed.barrier()
    
    out_path = '_'.join(args.checkpoint.split('/')[-2:])
    writer = open(os.path.join(args.out_dir, f'{out_path}.txt'), 'a')
    print(f"write results to file {os.path.join(args.out_dir, f'{out_path}.txt')}")
    for summary in summaries:
        print(summary)
        writer.write(f'{summary}\n')
    writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--datasets', type=str)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--num-beams', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--max-num', type=int, default=6)
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--load-in-8bit', action='store_true')
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--topk-probs', type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)

    args.datasets = args.datasets.split(',')
    print('datasets:', args.datasets)
    assert args.batch_size == 1, 'Only batch size 1 is supported'

    torch.distributed.init_process_group(
        backend='nccl',
        world_size=int(os.getenv('WORLD_SIZE', '1')),
        rank=int(os.getenv('RANK', '0')),
    )

    torch.cuda.set_device(int(os.getenv('LOCAL_RANK', 0)))

    model, tokenizer = load_model_and_tokenizer(args)
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    use_thumbnail = model.config.use_thumbnail

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    if total_params > 20 or args.dynamic:
        args.num_beams = 1
        print(f'[test] total_params: {total_params}B, use num_beams: {args.num_beams}')
    else:
        print(f'[test] total_params: {total_params}B')
    print(f'[test] image_size: {image_size}')
    print(f'[test] template: {model.config.template}')
    print(f'[test] dynamic_image_size: {args.dynamic}')
    print(f'[test] use_thumbnail: {use_thumbnail}')

    evaluate_chat_model(args)