from vision_process import process_vision_info

import torch
import json
import re
import os
from PIL import Image
from io import BytesIO
import base64
import numpy as np

def mask_text(text, mask_spans, method):
    if method == "replace":
        for mask in mask_spans:
            text = text.replace(mask, "[MASK]")
    elif method == "remove":
        for mask in mask_spans:
            text = text.replace(mask, "")

    text = re.sub(r"\s+", " ", text)
    return text

def base64_encode(image: Image.Image) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

def normalize_mask(mask, method="max"):
    if method == "max":
        return (mask.max() - mask) / (mask.max() - mask.min())
    elif method == "min":
        return (mask - mask.min()) / (mask.max() - mask.min())
    else:
        raise ValueError("Invalid method")
    
def enhance_mask(mask, coe):
    mask = mask - mask.mean()
    mask = mask / mask.std()
    mask = mask * coe
    mask = mask.clamp(0, 1)
    return mask

def refine_mask(mask, kernel_size, enhance_coe):

    mask = normalize_mask(mask, method="max")
    mask = enhance_mask(mask, enhance_coe)

    padding = kernel_size // 2
    conv = torch.nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False, padding_mode="replicate")
    conv.weight.data = torch.ones_like(conv.weight.data) / kernel_size ** 2
    conv.to(mask.device)

    mask = conv(mask.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return mask

def merge(mask, image, gray_degree):
    gray = np.ones_like(image) * gray_degree
    image_ndarray = np.array(image).astype("float32")
    mask_ndarray = np.array(mask).astype("float32")
    mask_ratio = mask_ndarray / 255
    blended_image = mask_ratio[:, :, None] * image_ndarray + (1 - mask_ratio[:, :, None]) * gray
    blended_image = Image.fromarray(blended_image.astype("uint8"))
    return blended_image

def merge_to_origin_image(image, mask):
    mask = mask.detach().cpu().numpy()
    mask = (mask * 255).astype("uint8")
    mask = Image.fromarray(mask).resize(image.size, Image.LANCZOS)
    blended_image = merge(mask, image, 0)

    return blended_image

def get_resized_size(image_path, processor):
    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image_path
            }
        ]
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

    image_grid_thw = inputs["image_grid_thw"][0].cpu().numpy().tolist()
    resized_height, resized_width = image_grid_thw[1], image_grid_thw[2]
    return resized_height, resized_width


def get_image_attention(prompt, response, image_path, model, processor, vision_start_token, vision_end_token, message_start_token, message_end_token, layer_ids):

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
                    "text": prompt
                }
            ]
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": response
                }
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

    image_grid_thw = inputs["image_grid_thw"][0].cpu().numpy().tolist()
    resized_height, resized_width = image_grid_thw[1], image_grid_thw[2]

    inputs.to(model.device)
    input_ids = inputs["input_ids"]

    vision_start_idx = torch.argwhere(input_ids == vision_start_token)[0, 1] + 1
    vision_end_idx = torch.argwhere(input_ids == vision_end_token)[0, 1]

    last_message_start_idx = torch.argwhere(input_ids == message_start_token)[-1, 1] + 3
    last_message_end_idx = torch.argwhere(input_ids == message_end_token)[-1, 1]

    attention_list = []

    with torch.inference_mode():
        outputs = model(**inputs, return_dict=True, output_attentions=True)
        attentions = outputs.attentions
        for layer_idx in layer_ids:
            attn = attentions[layer_idx][0]
            focus = attn[:, last_message_start_idx:last_message_end_idx, vision_start_idx:vision_end_idx] # attn area from last message to vision
            focus = focus.mean(dim=0)
            attention_list.append(focus)
    
    return attention_list, (resized_height, resized_width)

def convert_attention_to_mask(attentions):
    masks = []
    for focus in attentions:
        masks.append(focus.mean(dim=0))
    
    mask = torch.stack(masks).mean(dim=0)
    return mask

def get_inputs_grad(prompt, response, image_path, model, processor, vision_start_token, vision_end_token, message_start_token, message_end_token, label):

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
                    "text": prompt
                }
            ]
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": response
                }
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

    inputs.to(model.device)
    label = torch.tensor([label]).to(model.device)

    input_ids = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    attention_mask = inputs["attention_mask"]
    image_grid_thw = inputs["image_grid_thw"]

    resized_height, resized_width = image_grid_thw[0][1].item(), image_grid_thw[0][2].item()

    vision_start_idx = torch.argwhere(input_ids == vision_start_token)[0, 1] + 1
    vision_end_idx = torch.argwhere(input_ids == vision_end_token)[0, 1]

    last_message_start_idx = torch.argwhere(input_ids == message_start_token)[-1, 1] + 3
    last_message_end_idx = torch.argwhere(input_ids == message_end_token)[-1, 1]

    text_start_idx = vision_end_idx + 15
    text_end_idx = last_message_end_idx - 24
    text_input_ids = input_ids[:, text_start_idx:text_end_idx][0]

    with torch.inference_mode():
        inputs_embeds = model.model.embed_tokens(input_ids)
        pixel_values = pixel_values.type(model.visual.get_dtype())
        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw)
        n_image_tokens = (input_ids == model.config.image_token_id).sum().item()
        n_image_features = image_embeds.shape[0]
        if n_image_tokens != n_image_features:
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
            )
        image_mask = (
            (input_ids == model.config.image_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        attention_mask = attention_mask.to(inputs_embeds.device)

    model.zero_grad()
    model.train()

    inputs_embeds_with_grad = inputs_embeds.clone().detach().requires_grad_(True)
    
    with torch.enable_grad():
        outputs = model.model(
            input_ids=None,
            inputs_embeds=inputs_embeds_with_grad,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
        )
        hidden_states = outputs[0]
        logits = model.lm_head(hidden_states)
        logits = logits[:, -1, :]
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits, label)
        loss.backward()

    inputs_grad = inputs_embeds_with_grad.grad
    inputs_grad_norm = inputs_grad.norm(dim=-1)
    
    image_grad_norm = inputs_grad_norm[:, vision_start_idx:vision_end_idx][0]
    text_grad_norm = inputs_grad_norm[:, text_start_idx:text_end_idx][0]
    return image_grad_norm, text_grad_norm, (resized_height, resized_width), text_input_ids
