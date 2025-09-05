# import torch
#
# from diffusers import StableDiffusionPipeline
#
# # model_id = "CompVis/stable-diffusion-v1-4"
# model_id="stabilityai/stable-diffusion-xl-base-1.0"
# pipe = StableDiffusionPipeline.from_pretrained(model_id, dtype=torch.float32)
# pipe.load_lora_weights("lora_output_cpu")   # loads pytorch_lora_weights.bin
# pipe.to("cpu")
#
# image = pipe("please generate shoes pair where one shoes is black colour another one is off white colour", num_inference_steps=30).images[0]
# image.save("shoe.png")

import torch
from diffusers import StableDiffusionXLPipeline

# model_id = "CompVis/stable-diffusion-v1-4"
model_id="stabilityai/stable-diffusion-xl-base-1.0"
pipe = StableDiffusionXLPipeline.from_pretrained(model_id, dtype=torch.float32)
pipe.load_lora_weights("lora_output_cpu_1",prefix=None)   # loads pytorch_lora_weights.bin
pipe.to("cpu")
image = pipe("nike shoes with one black second pair red.",).images[0]
# image = pipe("please generate shoes pair where one shoes is black colour another one is off white colour", num_inference_steps=30).images[0]

image.save("shoe_prompt_1.png")



