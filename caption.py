
import os
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# pre-trained model: ViT for image features + GPT2 (transformer) for the caption
model_name = "nlpconnect/vit-gpt2-image-captioning"

print("Loading model... (first time it will download, so it can take a while)")
model = VisionEncoderDecoderModel.from_pretrained(model_name)
processor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)


def generate_caption(image_path):
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")

    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    output_ids = model.generate(pixel_values, max_length=16, num_beams=4)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return caption.strip()


while True:
    path = input("\nEnter image path (or q to quit): ").strip().strip('"')
    if path.lower() == "q":
        break
    if not os.path.exists(path):
        print("File not found, try again.")
        continue

    print("Caption:", generate_caption(path))
