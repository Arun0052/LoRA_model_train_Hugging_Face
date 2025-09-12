import os
import csv
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from datasets import Dataset as HFDataset
from diffusers import StableDiffusionXLPipeline
from diffusers.training_utils import EMAModel
from accelerate import Accelerator

# -----------------------------
# Custom dataset from images/ + captions.csv
# -----------------------------
class ImageCaptionDataset(Dataset):
    def __init__(self, image_dir, csv_file, resolution=1024):
        self.image_dir = image_dir
        self.samples = []
        with open(csv_file, newline='', encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(image_dir, row["filename"])
                if os.path.exists(img_path):
                    self.samples.append((img_path, row["caption"]))
        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, caption = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return {"pixel_values": self.transform(image), "text": caption}

# -----------------------------
# Training setup
# -----------------------------
from diffusers import UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModelWithProjection
from diffusers import StableDiffusionXLTrainer


# Dataset
train_dataset = ImageCaptionDataset(image_dir, csv_file, resolution=1024)

# Convert to HF Dataset for Trainer compatibility
hf_dataset = HFDataset.from_list([dict(pixel_values=imgcap["pixel_values"], text=imgcap["text"])
                                  for imgcap in train_dataset])

# Tokenizer
tokenizer_one = AutoTokenizer.from_pretrained(MODEL_NAME, subfolder="tokenizer")
tokenizer_two = AutoTokenizer.from_pretrained(MODEL_NAME, subfolder="tokenizer_2")

# Trainer
trainer = StableDiffusionXLTrainer(
    model_name=MODEL_NAME,
    train_dataset=train_dataset,
    output_dir=output_dir,
    resolution=1024,
    train_batch_size=1,
    gradient_accumulation_steps=4,
    max_train_steps=4000,
    learning_rate=1e-4,
    rank=16,
    lora_alpha=16,
    mixed_precision="fp16",
    seed=42,
)

if __name__ == "__main__":
    trainer.train()
    print(f"Training complete. LoRA weights saved in {output_dir}")
