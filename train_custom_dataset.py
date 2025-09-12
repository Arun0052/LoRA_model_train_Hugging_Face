import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm
from diffusers import DDPMScheduler, UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model

class ImageCaptionDataset(Dataset):
    def __init__(self, df, image_folder, transform, tokenizer):
        self.df = df
        self.image_folder = image_folder
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Use key-based access instead of attribute access
        img_name = row["image"]
        caption = row["caption"]

        image = Image.open(f"{self.image_folder}/{img_name}").convert("RGB")
        if self.transform:
            image = self.transform(image)

        tokens = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )

        return {
            "pixel_values": image,
            "input_ids": tokens.input_ids.squeeze(),
        }

def train_lora():
    device = "cpu"
    # model_id = "CompVis/stable-diffusion-v1-4"
    model_id = "stabilityai/stable-diffusion-xl-base-1.0"

    # Load components
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device)

    # Freeze original weights
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)

    # MODERN APPROACH: Use PEFT LoraConfig
    lora_config = LoraConfig(
        r=4,  # LoRA rank
        lora_alpha=4,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        lora_dropout=0.1,
    )

    # Apply LoRA to UNet
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # Setup optimizer for only LoRA parameters
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # Load dataset
    df = pd.read_csv("/home/arun/PycharmProjects/AppdeftAsisgnment/Custom/train/captions.csv")

    transforms_list = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.CenterCrop(512),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    dataset = ImageCaptionDataset(
        df,
        image_folder="/home/arun/PycharmProjects/AppdeftAsisgnment/Custom/train/",
        transform=transforms_list,
        tokenizer=tokenizer
    )

    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    print(f"Dataset size: {len(dataset)}")

    # Training loop
    unet.train()
    for epoch in range(5):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/5")

        for step, batch in enumerate(progress_bar):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)

            # Encode images to latent space
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # Encode text
            text_embeddings = text_encoder(input_ids)[0]

            # Add noise for diffusion training
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device)
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            # Predict noise
            noise_pred = unet(noisy_latents, timesteps, text_embeddings).sample

            # Compute loss
            loss = F.mse_loss(noise_pred, noise)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

            # Limit training for CPU testing
            if step >= 80:
                break

        avg_loss = total_loss / min(len(dataloader), 21)
        print(f"Epoch {epoch + 1} completed - Average Loss: {avg_loss:.4f}")

    # Save LoRA weights
    os.makedirs("./lora_output_cpu_2", exist_ok=True)
    unet.save_pretrained("./lora_output_cpu_2")

    #unet.save_attn_procs("./lora_output_cpu")

    # lora_state_dict = unet.attn_processors  # this is your LoRA adapters dict
    # # create a dummy pipeline to use the save helper
    # pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
    # pipe.save_lora_weights("lora_output_cpu", unet_lora_layers=lora_state_dict)
    print("✅ LoRA weights saved to ./lora_output_cpu_2")


if __name__ == "__main__":
    train_lora()
