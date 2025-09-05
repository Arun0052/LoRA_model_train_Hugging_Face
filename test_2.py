from diffusers import StableDiffusionXLPipeline
import torch

# Device & dtype
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = torch.float16 if device=="cuda" else torch.float32

# Load model
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=dtype,
    use_safetensors=True
)
pipe.load_lora_weights("lora_output_cpu_1")
pipe.to(device)

# Explicitly structured prompts
positive_prompt = """
A clean product shot of two shoes side by side,
left shoe matte black, right shoe bright red,
professional white seamless background,
even studio lighting, sharp focus,
no overlap, distinct separation,
8K resolution commercial photography
"""

negative_prompt = """
blurry, overlapping, deformed, distorted,
other shoes, artifacts, watermark, text,
shadows, clutter, low resolution, grainy,
poor lighting, amalgamated shapes
"""

image = pipe(
    prompt=positive_prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=35,
    guidance_scale=8.0,
    height=1024,
    width=1024
).images[0]

image.save("clean_black_red_shoes_without_nike_word.png")
