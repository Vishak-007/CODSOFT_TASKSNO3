# Task 3 - Image Captioning

This program takes an image and generates a caption for it. I used a pre-trained model from Hugging Face called `nlpconnect/vit-gpt2-image-captioning`.

## How it works
- A Vision Transformer (ViT) extracts features from the image
- GPT2 (a transformer model) uses those features to generate the caption
- I did not train the model myself, I just used the pre-trained one

## Requirements
```
pip install torch transformers pillow
```

## How to run
```
python caption.py
```
Then enter the path of any image (jpg/png). The first run downloads the model so it takes some time.

## What I learned
- How computer vision and NLP can be combined
- Using pre-trained models with the transformers library
- Basic idea of encoder-decoder models
"# CODSOFT_TASKSNO3" 
