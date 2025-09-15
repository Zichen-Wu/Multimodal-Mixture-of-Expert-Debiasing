import json
import argparse
import os


def get_category_preference(probs, image_biased_probs, text_biased_probs, label, threshold=0.1, image_strong_threshold=0.65, text_strong_threshold=0.65):
    '''
    0: no need to debias
    1: should debias by image only
    2: should debias by text only
    3. can debias by either
    '''

    p, ibp, tbp = probs[label], image_biased_probs[label], text_biased_probs[label]

    image, text = False, False
    strong_image, strong_text = False, False

    if tbp + threshold <= p:
        text = True
        if p < text_strong_threshold:
            strong_text = True
    if ibp + threshold <= p:
        image = True
        if p < image_strong_threshold:
            strong_image = True
    
    return image, text, strong_image, strong_text
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bias_source", choices=["gpt", "qwen2vl72bint4"], required=True)
    parser.add_argument("--prob_source", choices=["gpt", "7b", "72bint4", "internvl2_4b_verbalizer"], required=True)
    parser.add_argument("--layer_num", type=int, required=True)
    parser.add_argument("--image_bias_key", choices=["bbox", "attn_7b", "attn_72bint4", "attn_internvl2_4b"], required=True)
    parser.add_argument("--text_bias_key", choices=["replace", "remove"], required=True)
    parser.add_argument("--output_dir", required=True)

    args = parser.parse_args()
    bias_source = args.bias_source
    prob_source = args.prob_source
    image_bias_key = args.image_bias_key
    text_bias_key = args.text_bias_key
    output_dir = args.output_dir

    for split in ['train', "valid", "test"]:
        out_dir = f"{output_dir}/{bias_source}/{image_bias_key}_{text_bias_key}"
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)

        outf_all = open(f"{output_dir}/{bias_source}/{image_bias_key}_{text_bias_key}/{split}_category.jsonl", "w")

        with open(f"data/mmsd2.0/{split}.jsonl", "r") as f:
            label_data = {}
            for line in f:
                item = json.loads(line)
                image_id = item["image_id"]
                label = item["label"]
                text = item["text"]
                label_data[image_id] = {"label": label, "text": text}

        # image_biased_probs_at_layer = {}
        # with open(f"data/mmsd2.0/{bias_source}_clues/{split}_biased_prob_7b.jsonl", "r") as f:
        #     for line in f:
        #         item = json.loads(line)
        #         image_id = item["image_id"]
        #         image_biased_probs[image_id] = item[f"image_bias_attn_7b"]
                # image_biased_probs[image_id] = item[f"layer_{args.layer_num}"]

        distribution = {
            "image_debias": {"positive": 0, "negative": 0},
            "text_debias": {"positive": 0, "negative": 0},
            "strong_image_debias": {"positive": 0, "negative": 0},
            "strong_text_debias": {"positive": 0, "negative": 0},
        }

        with open(f"data/mmsd2.0/{bias_source}_clues/{split}_biased_prob_{prob_source}.jsonl", "r") as f:

            for line in f:
                item = json.loads(line)
                image_id = item["image_id"]
                probs = item["prob"]
                image_biased_probs = item[f"image_bias_{image_bias_key}"]
                # image_biased_probs = image_biased_probs_at_layer[image_id]
                text_biased_probs = item[f"text_bias_{text_bias_key}"]
                label = label_data[image_id]["label"]
                text = label_data[image_id]["text"]
                assert text == item["text"]
 
                should_image_debias, should_text_debias, should_strong_image_debias, should_strong_text_debias = get_category_preference(probs, image_biased_probs, text_biased_probs, label)

                for key, value in {"image_debias": should_image_debias, "text_debias": should_text_debias, "strong_image_debias": should_strong_image_debias, "strong_text_debias": should_strong_text_debias}.items():
                    if value:
                        if label:
                            distribution[key]["positive"] += 1
                        else:
                            distribution[key]["negative"] += 1

                outf_all.write(json.dumps({"image_id": image_id, "label": label, "text": text, "prob": probs, "image_biased_prob": image_biased_probs, "text_biased_prob": text_biased_probs, "should_image_debias": should_image_debias, "should_text_debias": should_text_debias, "should_image_debias_strong": should_strong_image_debias, "should_text_debias_strong": should_strong_text_debias}) + "\n")
            
        print(f"split: {split}")
        for key, value in distribution.items():
            print(f"{key}: {value}")

        outf_all.close()

