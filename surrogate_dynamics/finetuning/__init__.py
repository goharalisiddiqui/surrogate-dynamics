"""
Parameter-Efficient Fine-Tuning (PEFT) utilities for ``surrogate_dynamics`` models.
"""

from surrogate_dynamics.finetuning.lora import LoRALinear, apply_lora_to_module

__all__ = ["LoRALinear", "apply_lora_to_module"]
