# install Requirements
'''
pip install -r req.txt
'''

# To train run file 
'''
python train_custom_dataset.py
'''

### Step By Step Guide
Here is a step-by-step overview for training a LoRA model using the Hugging Face diffusers framework:

## Setup Environment

Clone diffusers repository and install it and required dependencies.

Configure 🤗 Accelerate for optimized multi-GPU or single-GPU training.

## Prepare Dataset

Use a dataset of images with captions appropriate for your concept.

Ensure dataset is in a compatible format, e.g., Hugging Face dataset with text captions.

## Configure LoRA Adapter

Set LoRA parameters like rank (r), alpha (scaling), target modules to insert LoRA weights.

Add LoRA adapter to the pretrained UNet model, enabling only LoRA layers to be trainable.

## Initialize Optimizer

Create an optimizer that optimizes only LoRA parameters with your chosen learning rate and other hyperparameters.

## Training Loop

Use the training script (e.g., train_text_to_image_lora.py) to train with your dataset.

Include parameters like batch size, epochs, gradient accumulation, learning rate scheduler, etc.

## Launch Training

Run the training command with appropriate environment variables set for model, dataset, output directory, etc.

Example command with accelerate launch involves specifying parameters for train steps, batch size, model paths, and output location.

## Validation and Checkpoints

Save checkpoints periodically.

Optionally, validate with prompts to monitor training progress.

## Use Trained LoRA Model

Load your base stable diffusion model with the trained LoRA weights for inference.

The LoRA weights are small and augment the base model efficiently.


