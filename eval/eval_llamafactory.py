import torch
import json
import os
import argparse
import re
import time
import shutil
import numpy as np
import subprocess
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from qwen2vl_vision_process import process_vision_info
from vllm import LLM, SamplingParams

ds_collections = {
    "mmsd2.0_imagedebias": {
        "valid_ID": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/valid_imagedebias_strong.json",
        "valid_all": "LLaMA-Factory/data/mmsd2.0/valid.json",
        "test_ID": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/test_imagedebias_strong.json",
        "test_all": "LLaMA-Factory/data/mmsd2.0/test.json"
    },
    "mmsd2.0_textdebias": {
        "valid_ID": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/valid_textdebias_strong.json",
        "valid_all": "LLaMA-Factory/data/mmsd2.0/valid.json",
        "test_ID": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/test_textdebias_strong.json",
        "test_all": "LLaMA-Factory/data/mmsd2.0/test.json"
    },
    "mmsd2.0_doubledebias": {
        "valid_ID_image": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/valid_imagedebias_strong.json",
        "valid_ID_text": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/valid_textdebias_strong.json",
        "valid_all": "LLaMA-Factory/data/mmsd2.0/valid.json",
        "test_ID_image": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/test_imagedebias_strong.json",
        "test_ID_text": "LLaMA-Factory/data/mmsd2.0/moedebias_qwen2vl72bint4_attn7b_replace/test_textdebias_strong.json",
        "test_all": "LLaMA-Factory/data/mmsd2.0/test.json"
    },
    "mvsa_vanilla": {
        "valid_all": "LLaMA-Factory/data/mvsa-multi/valid.json",
        "test_all": "LLaMA-Factory/data/mvsa-multi/test.json"
    }
}

labels = ["Yes", "No"]

def load_model(model_path):
    from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor
    processor = Qwen2VLProcessor.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        limit_mm_per_prompt={"image": 1, "video": 0},
        enable_lora=False,
        trust_remote_code=True,
    )
    return llm, processor

def evaluate_result(predictions, ground_truths):
    assert len(predictions) == len(ground_truths), "Length of predictions and ground truths must be the same"

    accuracy = accuracy_score(ground_truths, predictions)
    precision = precision_score(ground_truths, predictions)
    recall = recall_score(ground_truths, predictions)
    f1 = f1_score(ground_truths, predictions)

    return accuracy, precision, recall, f1

def format_input(processor, question, image_path):
    content = [
        {"type": "image", "image": image_path},
        {"type": "text", "text": question}
    ]
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    mm_data = {}
    if image_inputs:
        mm_data["image"] = image_inputs
    if video_inputs:
        mm_data["video"] = video_inputs
    
    llm_inputs = {
        "prompt": text,
        "multi_modal_data": mm_data
    }
    return llm_inputs

def convert_logprobs_to_predictions(logprobs):
    probs = [0, 0]
    for token, logprob in logprobs.items():
        if "y" in token.lower():
            probs[0] += logprob
        elif "n" in token.lower():
            probs[1] += logprob
    probs = np.array(probs)
    prediction = int(np.argmax(probs))
    return prediction, probs

def evaluate_model(args, model, processor):

    result_summaries = []
    for ds_name in args.datasets:
        for split in ds_collections[ds_name]:
            # read data
            data = []
            with open(ds_collections[ds_name][split], "r") as f:
                for item in json.load(f):
                    image_id = item["images"][0].split("/")[-1].split(".")[0]
                    question = re.findall(r"<image>\n(.*)", item["messages"][0]["content"], re.DOTALL)[0].strip()
                    image_path = item["images"][0]
                    annotation = labels.index(item["messages"][1]["content"])
                    data.append({
                        "image_id": image_id,
                        "question": question,
                        "image_path": image_path,
                        "annotation": annotation
                    })

            # generate predictions
            for item in tqdm(data):
                llm_inputs = format_input(processor, item["question"], item["image_path"])
                sampling_params = SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repetition_penalty=1.05,
                    logprobs=args.logprobs,
                    max_tokens=256
                )
                print(item["question"])
                outputs = model.generate([llm_inputs], sampling_params=sampling_params)[0].outputs[0]
                logprobs = outputs.logprobs[0]
                candidates = {v.decoded_token: v.logprob for v in logprobs.values()}
                prediction, probs = convert_logprobs_to_predictions(candidates)
                item["prediction"] = prediction
                item["probs"] = probs.tolist()
            
            predictions = [item["prediction"] for item in data]
            ground_truths = [item["annotation"] for item in data]

            accuracy, precision, recall, f1 = evaluate_result(predictions, ground_truths)

            print(f"Evaluating {ds_name} - {split} ...")
            results_file = f"{ds_name}_{split}.jsonl"
            results_file = os.path.join(args.output_dir, results_file)
            with open(results_file, "w") as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"Results saved to {results_file}")

            result_summaries.append({
                "checkpoint": args.checkpoint,
                "dataset": ds_name,
                "split": split,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })
    
    # Save the summary results
    summary_file = os.path.join(args.output_dir, "summary_results.json")
    with open(summary_file, "w") as f:
        for summary in result_summaries:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(f"Summary results saved to {summary_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the model on different datasets")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--datasets", type=str, required=True, help="List of datasets to evaluate, separated by commas")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save the results")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for sampling")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling")
    parser.add_argument("--logprobs", type=int, default=5, help="Number of logprobs to return")

    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    args.datasets = args.datasets.split(",")

    template_file = "custom_configs/merge_lora/qwen2vl_lora_export.yaml"
    with open(template_file, "r") as f:
        template = f.read()
    template = template.replace("{CHECKPOINT}", args.checkpoint)
    time_suffix = time.strftime('%y%m%d%H%M%S', time.localtime())
    template_file = "custom_configs/merge_lora/qwen2vl_lora_export_" + time_suffix + ".yaml"
    with open(template_file, "w") as f:
        f.write(template)
    command = ["llamafactory-cli", "export", template_file]
    try:
        subprocess.run(command, check=True)
        print("Exported successfully")
    except subprocess.CalledProcessError as e:
        print(f"Error during export: {e}")
        os.remove(template_file)
        exit(1)

    args.checkpoint = f"{args.checkpoint}/merged_model"

    model, processor = load_model(args.checkpoint)
    evaluate_model(args, model, processor)

    os.remove(template_file)
    shutil.rmtree(args.checkpoint)
    print("Cleaned up temporary files and directories")