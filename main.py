
import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import json
import re
import csv

# ------------------------
# 1. Load Model & Processor
# ------------------------
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    dtype="auto",
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(model_id)

# ------------------------
# 2. Function to extract fields from one image
# ------------------------
def extract_from_image(image_path):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {
                    "type": "text",
                    "text": (
                        "Extract the following fields from this purchase order page:\n"
                        "- Name_of_Party\n"
                        "- Ship_to_Party\n"
                        "- Bill_To_Party\n"
                        "- Customer PO\n"
                        "- Customer PO Date\n"
                        "- Item_Description1 (all product descriptions)\n"
                        "- Qty (corresponding quantities)\n\n"
                        "Return the result strictly as a JSON object in this format:\n"
                        "{\n"
                        "  \"Name_of_Party\": \"...\",\n"
                        "  \"Ship_to_Party\": \"...\",\n"
                        "  \"Bill_To_Party\": \"...\",\n"
                        "  \"Customer PO\": \"...\",\n"
                        "  \"Customer PO Date\": \"...\",\n"
                        "  \"Items\": [\n"
                        "    {\"Item_Description1\": \"...\", \"Qty\": \"...\"}\n"
                        "  ]\n"
                        "}\n"
                        "If some fields are missing on this page, leave them empty but keep the keys."
                    ),
                },
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=4096)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    try:
        match = re.search(r"\{.*\}", output_text, re.DOTALL)
        if match:
            output_text = match.group(0)
        return json.loads(output_text)
    except Exception:
        print(f"⚠️ Could not parse JSON for {image_path}")
        return {}

# ------------------------
# 3. Process a whole folder (all pages of one PO)
# ------------------------
def process_po_folder(folder_path, output_csv="extracted_po.csv"):
    all_items = []
    header_info = {
        "Name_of_Party": "",
        "Ship_to_Party": "",
        "Bill_To_Party": "",
        "Customer PO": "",
        "Customer PO Date": ""
    }

    for file_name in sorted(os.listdir(folder_path)):
        if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
            image_path = os.path.join(folder_path, file_name)
            data = extract_from_image(image_path)

            # Update header fields if found
            for key in header_info.keys():
                if data.get(key):
                    header_info[key] = data[key]

            # Collect items
            for item in data.get("Items", []):
                all_items.append(item)

    # Save to CSV
    csv_path = os.path.join(folder_path, output_csv)
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Name_of_Party",
            "Ship_to_Party",
            "Bill_To_Party",
            "Customer PO",
            "Customer PO Date",
            "Item_Description1",
            "Qty"
        ])

        for item in all_items:
            writer.writerow([
                header_info["Name_of_Party"],
                header_info["Ship_to_Party"],
                header_info["Bill_To_Party"],
                header_info["Customer PO"],
                header_info["Customer PO Date"],
                item.get("Item_Description1", ""),
                item.get("Qty", "")
            ])

    print(f"✅ Extracted data saved to {csv_path}")

# ------------------------
# 4. Example usage
# ------------------------
process_po_folder("/home/vinay/vinay/pdf_parsing/invoice_images/4500182731 Hem")