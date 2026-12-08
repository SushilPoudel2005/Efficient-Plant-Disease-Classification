# src/models.py
# Model definitions for ResNet-18 and ViT-Tiny + LoRA for plant disease classification.


def build_resnet18(num_classes, pretrained=True):
    # Build and configure a ResNet-18 classifier with a custom output head.
    raise NotImplementedError


def build_vit_tiny_lora(num_classes, lora_rank=8, lora_alpha=16, pretrained=True):
    # Build a ViT-Tiny backbone adapted with LoRA layers for parameter-efficient fine-tuning.
    raise NotImplementedError
