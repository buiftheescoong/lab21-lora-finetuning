# Lab 21 — External Links (Option B Submission)

**Học viên**: Bùi Thế Công — 2A202600008

## GitHub Repository

| Item | URL |
|------|-----|
| Lab notebook + results | https://github.com/buiftheescoong/lab21-lora-finetuning |

## HuggingFace Hub

| Artifact | URL |
|----------|-----|
| r=16 LoRA adapter (best rank) | https://huggingface.co/Cong233/qwen2.5-3b-vi-lab21-r16 |

## Notes

- Adapter được push với `ft_model.push_to_hub()` từ Cell D (Section 10 của notebook)
- Base model: `unsloth/Qwen2.5-3B-bnb-4bit`
- Để load adapter: `from peft import PeftModel; model = PeftModel.from_pretrained(base, "Cong233/qwen2.5-3b-vi-lab21-r16")`
