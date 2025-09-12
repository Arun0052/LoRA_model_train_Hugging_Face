import os
import torch
from diffusers import StableDiffusionXLPipeline
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp


def generate_image(prompt_data, model_dir, output_base_dir):
    """
    Function to generate an image given prompt data.
    This runs inside its own process.
    """
    try:
        # Set device and dtype inside each process
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"Process {os.getpid()}: Starting generation for {prompt_data['image_name']} on {device}")

        # Load model inside each process
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=dtype,
            use_safetensors=True
        )

        if os.path.exists(model_dir):
            pipe.load_lora_weights(model_dir)

        pipe.to(device)

        # Generate image
        image = pipe(
            prompt=prompt_data['positive_prompt'],
            negative_prompt=prompt_data['negative_prompt'],
            num_inference_steps=prompt_data.get('num_inference_steps', 35),
            guidance_scale=prompt_data.get('guidance_scale', 8.0),
            height=prompt_data.get('height', 1024),
            width=prompt_data.get('width', 1024)
        ).images[0]

        # Save image
        output_path = os.path.join(output_base_dir, prompt_data['image_name'])
        image.save(output_path)

        # Clean up GPU memory
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return prompt_data['image_name'], True, f"Saved → {output_path}"

    except Exception as e:
        return prompt_data['image_name'], False, f"Error: {str(e)}"


def main():
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_base_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "Assets", "Nike"))
    model_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "model_dir"))
    os.makedirs(output_base_dir, exist_ok=True)

    print(f"Output directory: {output_base_dir}")
    print(f"Model directory: {model_dir}")
    prompts_config = [
        {
            'image_name': 'sneaker_1_without_brand.jpg',
            'positive_prompt': "A realistic studio photo of white leather low-top sneakers, isolated on a clean background, high-resolution, sharp focus, realistic texture, no text or watermark.",
            'negative_prompt': "blurry, overlapping, deformed, distorted, artifacts, watermark, text, clutter, low resolution, grainy, poor lighting, unrealistic shapes"
        },
        {
            'image_name': 'sneaker_2_without_brand.jpg',
            'positive_prompt': "A product photo of sports shoes displayed on a black background, dramatic lighting, high-resolution, sharp focus, professional studio quality.",
            'negative_prompt': "blurry, deformed, distorted, artifacts, watermark, text, poor quality, low resolution, cluttered background, oversaturated, unrealistic colors"
        },
        {
            'image_name': 'sneaker_3_without_brand.jpg',
            'positive_prompt': "A professional studio shot of retro basketball sneakers in black, red, and grey colors, isolated on a white background, high-resolution, sharp focus.",
            'negative_prompt': "blurry, low quality, deformed, distorted, artifacts, watermark, text, poor lighting, grainy, cluttered, messy arrangement"
        },
        {
            'image_name': 'sneaker_4_without_brand.jpg',
            'positive_prompt': "A product showcase of signature basketball sneakers in nebula purple and peach tie-dye color style, photographed with studio lighting, sharp details, realistic texture.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, oversaturated, cluttered, grainy, poor lighting"
        },
        {
            'image_name': 'sneaker_5_without_brand.jpg',
            'positive_prompt': "A professional photo of men's running shoes with advanced cushioning, displayed against a white background, high-resolution, sharp focus, clean studio setting.",
            'negative_prompt': "blurry, overlapping, deformed, distorted, poor lighting, artifacts, watermark, text, clutter"
        },
        {
            'image_name': 'sneaker_6_without_brand.jpg',
            'positive_prompt': "A lifestyle product photo of women's running trainers in pink, grey, and green, displayed against a neutral background, high-resolution, sharp focus.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, low resolution, poor lighting, cluttered background"
        },
        {
            'image_name': 'sneaker_7_without_brand.jpg',
            'positive_prompt': "A fashion studio shot of a white sneaker on a blue gradient background, men's lifestyle sport shoe, high-resolution, sharp focus, professional photography.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, oversaturated colors, low resolution, poor lighting"
        },
        {
            'image_name': 'sneaker_8_without_brand.jpg',
            'positive_prompt': "A studio shot of red skater sneakers, isolated on a white background, sharp focus, high-resolution, realistic texture, clean presentation.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, clutter, poor lighting, unrealistic colors"
        },
        {
            'image_name': 'sneaker_9_without_brand.jpg',
            'positive_prompt': "A product showcase photo of classic basketball sneakers in a hypebeast streetwear style, photographed in natural lighting, sharp focus, realistic details.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, poor lighting, grainy, cluttered, messy composition"
        },
        {
            'image_name': 'sneaker_10_without_brand.jpg',
            'positive_prompt': "A studio display of black and white high-top sneakers, photographed in a Milan store setting, sharp focus, high-resolution, professional product shot.",
            'negative_prompt': "blurry, distorted, artifacts, watermark, text, cluttered background, poor lighting, low resolution"
        }
    ]

    # Add common parameters to each config
    for cfg in prompts_config:
        cfg.update({
            'num_inference_steps': 35,
            'guidance_scale': 8.0,
            'height': 1024,
            'width': 1024
            })

    print(f"Starting generation of {len(prompts_config)} images...")

    # Important: For GPU workloads, use max_workers=1 to avoid CUDA context issues
    # If you have multiple GPUs, you can increase this number
    max_workers = 1 if torch.cuda.is_available() else 2

    results = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(generate_image, cfg, model_dir, output_base_dir): cfg['image_name']
            for cfg in prompts_config
        }

        completed = 0
        for future in as_completed(future_to_name):
            image_name = future_to_name[future]
            try:
                img_name, success, message = future.result()
                results[img_name] = {"success": success, "message": message}
                completed += 1
                status = '✓' if success else '✗'
                print(f"[{completed}/{len(prompts_config)}] {status} {img_name}: {message}")
            except Exception as e:
                results[image_name] = {"success": False, "message": str(e)}
                completed += 1
                print(f"[{completed}/{len(prompts_config)}] ✗ {image_name}: Exception {e}")

    # Print summary
    successful = sum(1 for r in results.values() if r['success'])
    print(f"\n{'=' * 60}")
    print(f"GENERATION COMPLETE: {successful}/{len(prompts_config)} images successful")
    print(f"{'=' * 60}")


# Alternative: Threading version for better GPU memory sharing
def generate_image_threaded(prompt_data, pipe, output_base_dir, lock):
    """
    Threaded version that shares a single model instance
    """
    try:
        with lock:  # Ensure only one thread uses the model at a time
            print(f"Generating {prompt_data['image_name']}...")

            image = pipe(
                prompt=prompt_data['positive_prompt'],
                negative_prompt=prompt_data['negative_prompt'],
                num_inference_steps=prompt_data.get('num_inference_steps', 35),
                guidance_scale=prompt_data.get('guidance_scale', 8.0),
                height=prompt_data.get('height', 1024),
                width=prompt_data.get('width', 1024)
            ).images[0]

        # Save image (can be done outside lock)
        output_path = os.path.join(output_base_dir, prompt_data['image_name'])
        image.save(output_path)

        return prompt_data['image_name'], True, f"Saved → {output_path}"

    except Exception as e:
        return prompt_data['image_name'], False, f"Error: {str(e)}"


def main_threaded():
    """Alternative main function using threading instead of multiprocessing"""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    # Same setup as before
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_base_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "Assets", "Nike"))
    model_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "model_dir"))
    os.makedirs(output_base_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Load model once
    print("Loading model...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=dtype,
        use_safetensors=True
    )
    if os.path.exists(model_dir):
        pipe.load_lora_weights(model_dir)
    pipe.to(device)

    # Same prompts_config as above...
    # (shortened for brevity - use the same list from main())

    lock = threading.Lock()
    results = {}

    # Use threading with shared model
    with ThreadPoolExecutor(max_workers=1) as executor:  # Sequential for GPU safety
        # Submit tasks...
        pass


if __name__ == "__main__":
    # Set multiprocessing start method for compatibility
    if hasattr(mp, 'set_start_method'):
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # Already set

    main()  # Use multiprocessing version
    # main_threaded()  # Or use threading version