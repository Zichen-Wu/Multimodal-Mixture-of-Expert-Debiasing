from transformers import (
    AutoProcessor,
    Qwen2VLProcessor,
    Qwen2VLForConditionalGeneration,
    LlavaNextProcessor,
    LlavaNextForConditionalGeneration,
)
from vllm import LLM, SamplingParams
from vision_process import process_vision_info
import torch
from PIL import Image

def load_model(model_path, enable_vllm=False, flash_attn=False):

    if "Qwen2" in model_path or "qwen2" in model_path:
        processor = Qwen2VLProcessor.from_pretrained(model_path,)
    elif "llava-v1.6" in model_path:
        processor = LlavaNextProcessor.from_pretrained(model_path)
    elif "InternVL" in model_path or "internvl" in model_path:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

    if enable_vllm:
        llm = LLM(
            model=model_path,
            limit_mm_per_prompt={"image": 1, "video": 0},
            enable_lora=False,
            trust_remote_code=True,
        )
        return llm, processor
    else:
        if "Qwen2" in model_path or "qwen2" in model_path:
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype="auto",
                attn_implementation="flash_attention_2" if flash_attn else "sdpa",
                device_map="auto"
            )
        elif "llava-v1.6" in model_path:
            model = LlavaNextForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype="auto",
                attn_implementation="flash_attention_2" if flash_attn else "sdpa",
                device_map="auto"
            )

        return model, processor

def format_input_internvl(processor, prompt, image_paths=None, enable_vllm=True):
    assert enable_vllm == True, "InternVL only supports VLLM"
    from vllm.multimodal.utils import fetch_image

    if image_paths is None:
        messages = [{"role": "user", "content": prompt}]
    else:
        placeholders = "\n".join(f"Image-{i}: <image>\n"
                                for i, _ in enumerate(image_paths, start=1))
        messages = [{'role': 'user', 'content': f"{placeholders}\n{prompt}"}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    mm_data = {}
    if image_paths is not None:
        mm_data["image"] = [Image.open(path).convert("RGB") for path in image_paths]
    
    llm_inputs = {
        "prompt": text,
        "multi_modal_data": mm_data
    }
    return llm_inputs

def format_input(processor, prompt, image_paths=None, enable_vllm=False):
    
    if image_paths is None:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    else:
        placeholders = [{"type": "image", "image": url} for url in image_paths]
        messages = [
            {
                "role": "user",
                "content": [
                    *placeholders,
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    if enable_vllm:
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
    else:
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        return inputs

def create_verbalizer(processor, label_words):
    verbalizer = []
    for words in label_words:
        label_id = processor.tokenizer.convert_tokens_to_ids(words)
        verbalizer.append(label_id)
    return verbalizer

def generate(args, model, processor, inputs, enable_vllm=False):
    
    if enable_vllm:
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=1.05,
            logprobs=args.logprobs,
            max_tokens=256
        )
        outputs = model.generate([inputs], sampling_params=sampling_params)[0].outputs[0]
        generated_text = outputs.text
        logprobs = outputs.logprobs[0]
        candidates = {v.decoded_token: v.logprob for v in logprobs.values()}
        return generated_text, candidates

    else:
        inputs.to(model.device)
        output = model.generate(
            **inputs,
            do_sample=True if args.temperature > 0 else False,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=256,
            num_return_sequences=3,
            return_dict_in_generate=True,
            output_scores=False,
            use_cache=True
        )
        generated_ids = output.sequences
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        return output_text

def get_prob(model, inputs, verbalizer, enable_vllm=False):
    
    assert enable_vllm == False, "VLLM does not support get_prob method"
    inputs.to(model.device)

    with torch.inference_mode():
        outputs = model(**inputs, return_dict=True)
        logits = outputs.logits
        logits = logits[:, -1, verbalizer]
        probs = logits.softmax(dim=-1)

    return probs