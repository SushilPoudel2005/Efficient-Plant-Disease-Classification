# src/models.py
# Model builders and parameter/size accounting for ResNet-18 (full fine-tuning)
# and ViT-Tiny with PEFT LoRA.

import os
import tempfile
import timm
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model


def build_resnet18(num_classes: int = 38, pretrained: bool = True) -> nn.Module:
    """
    Build ImageNet-pretrained ResNet-18 with all layers unfrozen for full fine-tuning.
    """
    model = timm.create_model(
        "resnet18",
        pretrained=pretrained,
        num_classes=num_classes,
    )
    for param in model.parameters():
        param.requires_grad = True
    return model


def build_vit_lora(
    num_classes: int = 38,
    pretrained: bool = True,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> nn.Module:
    """
    Build ImageNet-pretrained ViT-Tiny (~5.7M params) with frozen backbone weights,
    trainable LoRA adapters on attention projections (qkv, proj), and a trainable
    38-class classification head.
    """
    base_model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )

    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=["qkv", "proj"],
        lora_dropout=dropout,
        bias="none",
        modules_to_save=["head"],
    )

    model = get_peft_model(base_model, lora_config)
    return model


def get_model_stats(model: nn.Module, save_trainable_only: bool = False) -> dict:
    """
    Compute total parameters, trainable parameters, trainable %, and serialized
    checkpoint size in MB (adapters + head if save_trainable_only=True).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        if save_trainable_only:
            state = {
                k: v.cpu()
                for k, v in model.state_dict().items()
                if any(
                    k == name or k.startswith(name)
                    for name, p in model.named_parameters()
                    if p.requires_grad
                )
            }
        else:
            state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(state, tmp_path)
        size_mb = os.path.getsize(tmp_path) / (1024 ** 2)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 2),
        "model_size_mb": round(size_mb, 2),
    }
