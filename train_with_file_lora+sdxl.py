try:
    import os
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    import pandas as pd
    from tqdm import tqdm
    from diffusers import DDPMScheduler, UNet2DConditionModel, AutoencoderKL
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from peft import LoraConfig, get_peft_model
except Exception as e:
    print(str(e))

try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device=="cuda" else torch.float32
except:
    print("device not found")

model_id = "stabilityai/stable-diffusion-xl-base-1.0"
image_dir = os.path.join(os.getcwd()+"train")
csv_file = os.path.join(os.getcwd()+"captions.csv")
output_dir = "lora_out"
epoch_number= int(20)

if os.path.isdir(output_dir):
    print(f"Directory already exists: {output_dir}")
else:
    os.makedirs(output_dir)
    print(f"Created new directory: {output_dir}")

try:
    df = pd.read_csv(image_dir)
except Exception as e:
    print("Error Occured while read csv", e)


class ImageCaptionDataset(Dataset):
    try:
        def __init__(self, df, image_folder, transform, tokenizer):
            self.df = df
            self.image_folder = image_folder
            self.transform = transform
            self.tokenizer = tokenizer

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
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
    except Exception as e:
        print("Error in ImageCaptionDatset method",e)

def train_lora():
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2").to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device)

    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    vae.requires_grad_(False)

    lora_config = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        lora_dropout=0.1,
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    transforms_list = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.CenterCrop(512),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    dataset = ImageCaptionDataset(
        df,
        image_folder=image_dir,
        transform=transforms_list,
        tokenizer=tokenizer
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    print(f"Dataset size: {len(dataset)}")

    # --- Training Loop ---
    unet.train()
    for epoch in range(epoch_number):
        try:
            total_loss = 0
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/5")
            for step, batch in enumerate(progress_bar):
                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)

                # Encode images to latent space
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                # SDXL text encoders - CORRECTED
                with torch.no_grad():
                    prompt_embeds_1 = text_encoder(input_ids)[0]
                    enc_out_2 = text_encoder_2(input_ids)
                    prompt_embeds_2 = enc_out_2.last_hidden_state
                    pooled_prompt_embeds = enc_out_2.text_embeds

                # Concatenate → (batch, seq_len, 2048)
                prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

                # Conditioning
                batch_size = latents.shape[0]
                add_time_ids = torch.zeros(batch_size, 6).to(device)
                added_cond_kwargs = {
                    "text_embeds": pooled_prompt_embeds,
                    "time_ids": add_time_ids
                }

                # Add noise
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (batch_size,), device=device)
                noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                # Predict noise
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs
                ).sample

                # Loss + optimize
                loss = F.mse_loss(noise_pred, noise)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        except Exception as e:
            print("Error in loop epoch",e)
        avg_loss = total_loss / min(len(dataloader), 21)
        print(f"Epoch {epoch+1} completed - Average Loss: {avg_loss:.4f}")

    # --- Save LoRA ---
    unet.save_pretrained(output_dir)
    print("✅ LoRA weights saved to ./lora_output_cpu_2")

if __name__ == "__main__":
    train_lora()
