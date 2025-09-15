import torch
import os
import sys
import json
from transformers import AutoTokenizer
from image_utils import load_image
import math
from tqdm import tqdm
from PIL import Image
from debias_utils import refine_mask, merge_to_origin_image

# 添加 InternVL 项目根目录到 Python 路径中
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append("InternVL/internvl_chat")

from internvl.model import InternVLChatConfig
from internvl.model import InternVLChatModel
from internvl.conversation import get_conv_template

config = InternVLChatConfig.from_pretrained(
    "/home/LLMs/InternVL/InternVL2_5-4B-MPO"
)
config.llm_config._attn_implementation = "eager"

model = InternVLChatModel.from_pretrained(
    "/home/LLMs/InternVL/InternVL2_5-4B-MPO",
    config=config,
    torch_dtype=torch.bfloat16,
    attn_implementation='eager'
).eval().cuda()

tokenizer = AutoTokenizer.from_pretrained("/home/LLMs/InternVL/InternVL2_5-4B-MPO", trust_remote_code=True, use_fast=False)
IMG_START_TOKEN='<img>'
IMG_END_TOKEN='</img>'
IMG_CONTEXT_TOKEN='<IMG_CONTEXT>'
img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
template = get_conv_template(model.template)
template.system_message = model.system_message
eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
num_image_token = model.num_image_token
image_start_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
image_end_id = tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
message_start_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
message_end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')

with open("prompt/gen_image_clues.txt", "r") as f:
    prompt = f.read()

for split in ["train"]:
    with open(f"data/mvsa-multi/qwen2_5_vl_72b_clues/clues_info.jsonl", "r") as f:
        data = [json.loads(line) for line in f]

    for item in tqdm(data):
        image_id = item["image_id"]
        text = item["text"]
        image_analysis = item['image_clue']
        image_path = item["image"]
        image = Image.open(image_path)
        target_aspect_ratio, image_size, pixel_values = load_image(image_path)
        pixel_values = pixel_values.to(torch.bfloat16).cuda()
        
        num_patches_list = [pixel_values.shape[0]]
        current_template = get_conv_template(model.template)
        current_template.append_message(template.roles[0], '<image>\n' + prompt % text)
        current_template.append_message(template.roles[1], image_analysis)
        query = current_template.get_prompt()

        for num_patches in num_patches_list:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
        
        model_inputs = tokenizer(query, return_tensors='pt')
        input_ids = model_inputs['input_ids'].cuda()
        attention_mask = model_inputs['attention_mask'].cuda()

        vision_start_idx = torch.argwhere(input_ids == image_start_id)[0, 1] + 1
        vision_end_idx = torch.argwhere(input_ids == image_end_id)[0, 1]

        last_message_start_idx = torch.argwhere(input_ids == message_start_id)[-1, 1] + 3
        last_message_end_idx = torch.argwhere(input_ids == message_end_id)[-1, 1]
        
        vit_embeds = model.extract_feature(pixel_values)
        input_embeds = model.language_model.get_input_embeddings()(input_ids)
        batch_size, seq_len, embed_size = input_embeds.size()
        input_embeds = input_embeds.reshape(-1, embed_size)
        input_ids = input_ids.reshape(-1)
        selected = (input_ids == img_context_token_id)
        input_embeds[selected] = vit_embeds.reshape(-1, embed_size).to(input_embeds.device)
        input_embeds = input_embeds.reshape(batch_size, seq_len, embed_size)
        
        image_patches_region_len = target_aspect_ratio[0] * target_aspect_ratio[1] * num_image_token
        width, height = target_aspect_ratio[0] * 16, target_aspect_ratio[1] * 16

            
        try:
            attention_list = []
            with torch.inference_mode():
                outputs = model.language_model(
                    attention_mask=attention_mask,
                    inputs_embeds=input_embeds,
                    return_dict=True,
                    output_attentions=True
                )

                attentions = outputs.attentions
                for layer_id, attention in enumerate(attentions):
                    attn = attention[0]
                    focus = attn[:, last_message_start_idx:last_message_end_idx, vision_start_idx:vision_end_idx]
                    focus = focus.mean(dim=0)

                    attention_list.append(focus)
            
            attention_list = [attention_list[i].to('cpu').detach() for i in range(len(attention_list))]
            attentions = torch.stack(attention_list, dim=0)
            torch.save(attentions, '{}/{}.pt'.format("data/mvsa-multi/qwen2_5_vl_72b_clues/image_attn_internvl2_5_4b", image_id))
        except:
            print(image_patches_region_len)
            continue

        attentions_restricted = attentions[-4:-1, :, :image_patches_region_len].mean(dim=1).mean(dim=0)
        mask = attentions_restricted.float().reshape(height, width)
        mask = refine_mask(mask, kernel_size=5, enhance_coe=5)
        merged_image = merge_to_origin_image(image, mask)

        merged_image.save(f"data/mvsa-multi/qwen2_5_vl_72b_clues/masked_image_attn_internvl2_5_4b/{image_id}.jpg")