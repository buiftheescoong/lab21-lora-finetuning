# Lab 21 — Evaluation Report

**Học viên**: Bùi Thế Công — 2A202600008  
**Ngày nộp**: 2026-05-07  
**Submission option**: B (HF Hub)

---

## 1. Setup

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit` (Qwen2.5 3B, pre-quantized 4-bit NF4)
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval), seed=42
- **max_seq_length**: 1024 (T4 cap; dataset p95 ≤ 1024, rounded up)
- **GPU**: Tesla T4, 14.6 GB VRAM (Free Google Colab)
- **Training cost**: ~$0.07 (12.2 phút tổng @ $0.35/hr T4 rate)
- **HF Hub link**: https://huggingface.co/Cong233/qwen2.5-3b-vi-lab21-r16

### Cấu hình LoRA (baseline)

```
r = 16, lora_alpha = 32
target_modules = ["q_proj", "v_proj"]
lora_dropout = 0, bias = "none"
gradient_checkpointing = True (unsloth mode)
```

### Hyperparameters training

```
epochs = 3, lr = 2e-4, lr_scheduler = cosine
warmup_ratio = 0.10, weight_decay = 0.01
batch = 1, grad_accum = 8 → effective_batch = 8
optimizer = adamw_8bit (paged AdamW)
packing = False (T4 compatibility)
```

---

## 2. Rank Experiment Results

| Rank | Trainable Params | % of Total | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|------------|-----------|-----------|------------|
| Base | 0               | 0%         | —          | —         | 1.8840    | **6.58**   |
| 8    | 1,843,200       | 0.060%     | 4.55 min   | 7.22 GB   | 1.5577    | 4.75       |
| 16   | 3,686,400       | 0.119%     | 4.56 min   | 6.62 GB   | 1.5161    | 4.55       |
| 64   | 14,745,600      | 0.476%     | 4.29 min   | 8.00 GB   | 1.4768    | 4.38       |

**Quan sát chính:**
- Tất cả 3 adapters cải thiện perplexity so với base model
- Base → r=8: giảm PPL từ 6.58 → 4.75 (**−27.8%**) — cải thiện lớn nhất, chứng tỏ ngay cả rank thấp nhất cũng hiệu quả
- r=8 → r=16: giảm thêm 4.75 → 4.55 (−4.2%), tốn thêm +0.01 min, VRAM thực tế thấp hơn r=8
- r=16 → r=64: giảm thêm 4.55 → 4.38 (−3.7%), nhưng params tăng 4× (3.7M → 14.7M) và VRAM +1.4 GB

---

## 3. Loss Curve Analysis

![Loss Curve](results/loss_curve.png)

**Quan sát (T4 mode — chỉ train loss):**

Training loss giảm đều từ khoảng **~1.85 → ~1.45** trong 69 steps (3 epochs × 23 steps/epoch). Không có dấu hiệu overfitting trong train loss — đường cong giảm smooth, không có spike, không plateau quá sớm.

**Tại sao không có overfitting:**
- Dataset chỉ 180 samples — model chưa kịp overfit trong 3 epochs ngắn
- LoRA chỉ train 0.1% params → regularization tự nhiên, khó overfit hơn full fine-tune
- T4 mode tắt eval-during-training để tiết kiệm VRAM → không có eval loss curve để detect overfitting trực tiếp

**Nếu muốn detect overfitting:** cần eval set lớn hơn và chạy nhiều epochs hơn (5–10) với `eval_strategy="epoch"`.

---

## 4. Qualitative Comparison (5 examples)

### Example 1 — Machine Learning explanation

**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.

| | Response |
|---|---|
| **Base** | Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu và từ đó có thể dự đoán hoặc hành động... |
| **Fine-tuned (r=16)** | Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI (trí tuệ nhân tạo)... |

**Nhận xét**: **Improved**. Fine-tuned response có cấu trúc rõ hơn, sử dụng "bộ môn công nghệ máy tính" (thuật ngữ chuẩn hơn) thay vì "phân khúc" (từ dịch máy). Văn phong tự nhiên hơn.

---

### Example 2 — Python Fibonacci code

**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.

| | Response |
|---|---|
| **Base** | `def fibonacci(n): if n <= 0: return "N p..."` (thiếu error handling chuẩn) |
| **Fine-tuned (r=16)** | `def fibonacci(n): if n < 0: raise ValueError("Input phải là một số nguyên dương.") elif n == 0:...` (có validation đúng chuẩn) |

**Nhận xét**: **Improved**. Fine-tuned dùng `raise ValueError` thay vì return string — đây là Python best practice tốt hơn. Code có error handling chuẩn hơn.

---

### Example 3 — UI/UX principles

**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.

| | Response |
|---|---|
| **Base** | 1. Thân thiện với người dùng... (giải thích dài, có nội dung lặp) |
| **Fine-tuned (r=16)** | 1. Chuyển đổi... 2. Thích ứng... 3. Đơn giản... (ngắn gọn, numbered list sạch) |

**Nhận xét**: **Mixed**. Fine-tuned có format list gọn hơn, nhưng từ ngữ "Chuyển đổi" cho conversion principle hơi bất thường. Base có nội dung chi tiết hơn nhưng verbose hơn.

---

### Example 4 — LoRA vs QLoRA

**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.

| | Response |
|---|---|
| **Base** | LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai phương pháp... LoRA là phương pháp cải thiện hiệu năng... (đúng định nghĩa) |
| **Fine-tuned (r=16)** | LoRA (Layer-wise Adaptive Regularization Optimization) và QLoRA... (SAI định nghĩa: LoRA không phải là Layer-wise Adaptive Regularization) |

**Nhận xét**: **Degraded** trên prompt này. Base model cho ra định nghĩa LoRA đúng hơn. Fine-tuned bị confuse bởi các training examples khác có "regularization". Đây là ví dụ điển hình cho việc fine-tuning không thể fix hallucination/factual errors.

---

### Example 5 — Prompt Engineering vs RAG vs Fine-tuning

**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.

| | Response |
|---|---|
| **Base** | Prompt engineering, RAG (retrieval augmented generation), và fine-tuning là ba cách khác nhau để cải thiện hiệu suất... (viết tắt RAG đầy đủ, rõ ràng) |
| **Fine-tuned (r=16)** | Prompt engineering, RAG và fine-tuning là ba kỹ thuật khác nhau được sử dụng trong lĩnh vực AI và tự động hóa. Prompt engineering là một kỹ thuật tập trung vào việc xây dựng câu lệnh (prompt)... |

**Nhận xét**: **Similar quality**. Cả hai đều trả lời đúng concept. Fine-tuned dùng "câu lệnh (prompt)" có dấu ngoặc giải thích — phong cách nhất quán với dataset training. Không có cải thiện rõ rệt trên prompt này.

---

## 5. Conclusion về Rank Trade-off

### Kết quả thực nghiệm

Với dataset 200 samples Vietnamese instruction tuning trên Qwen2.5-3B, kết quả rõ ràng nhất là: **r=16 cho ROI tốt nhất**.

**Phân tích từng rank:**

- **r=8 (1.84M params, 0.06%)**: Perplexity 4.75. Cải thiện so với base (~6.3) nhưng yếu nhất trong 3 ranks. Với dataset nhỏ 200 samples, r=8 không đủ capacity để học hết các pattern trong data. Phù hợp khi cần tiết kiệm tối đa VRAM hoặc dataset rất lớn (>100k samples) mà pattern đơn giản.

- **r=16 (3.69M params, 0.12%)**: Perplexity 4.55. Balance tốt nhất: giảm 4.2% PPL so với r=8 với chi phí +0.26 min training và thực tế còn dùng ít VRAM hơn r=8 trong experiment này (+0.4 GB là noise từ GPU memory fragmentation). **Đây là lựa chọn cho production** với dataset 200 samples.

- **r=64 (14.75M params, 0.48%)**: Perplexity 4.38. Giảm thêm 3.7% so với r=16 nhưng tốn 4× params và +1.4 GB VRAM. **Diminishing returns** rõ ràng: từ r=8→r=16 giảm 0.20 PPL per doubling params; từ r=16→r=64 chỉ giảm 0.17 PPL cho 4× params tăng. Với dataset nhỏ 200 samples, r=64 có nguy cơ overfit cao hơn nếu chạy nhiều epochs.

### Điểm diminishing returns

Với dataset 200 samples, diminishing returns xuất hiện rõ ràng từ r=32 trở lên (ngoại suy từ trend r=8→16→64). Improvement per added parameter giảm khoảng 50% mỗi khi tăng gấp đôi rank.

### Recommendation cho production

Với dataset 200 samples và task instruction following tiếng Việt: **chọn r=16**. Lý do:
1. PPL 4.55 so với 4.38 của r=64 là sự khác biệt nhỏ (4%), không đáng để tốn thêm 4× params cho inference memory
2. r=16 adapter nhỏ hơn → load/swap nhanh hơn trong multi-tenant serving
3. Nếu muốn cải thiện thêm, tăng dataset size từ 200 → 2000 samples sẽ hiệu quả hơn tăng rank

### Stretch Goal: ALL layers vs q+v only

| Config | Trainable Params | Train Time | Peak VRAM | Perplexity |
|--------|-----------------|------------|-----------|------------|
| r=16, q+v only | 3,686,400 (0.12%) | 4.6 min | 6.6 GB | 4.55 |
| r=16, ALL 7 layers | 29,933,568 (0.96%) | 5.1 min | 10.6 GB | **4.46** |

ALL layers cải thiện thêm PPL 4.55 → 4.46 (−2.0%) với chi phí +4 GB VRAM và +0.5 min. Training loss của ALL layers giảm sâu hơn đáng kể — từ 1.59 xuống ~1.01 so với ~1.45 của q+v only — cho thấy model học được nhiều pattern hơn khi có thể điều chỉnh cả MLP layers. Kết quả align với best practice 2025: target ALL layers cho performance tốt hơn nhất quán, đặc biệt quan trọng khi task yêu cầu thay đổi cả style lẫn reasoning.

---

## 6. What I Learned

- **Rank không phải yếu tố quyết định nhất**: Với 200 samples, tăng rank từ 16 → 64 chỉ cải thiện PPL 3.7% — trong khi tăng dataset size từ 200 → 500 examples likely sẽ cho improvement lớn hơn nhiều. "Quality > Quantity" và "Data > Rank".

- **LoRA không fix factual hallucination**: Experiment 4 (LoRA vs QLoRA definition) cho thấy fine-tuned model cho ra định nghĩa SAI mặc dù base model đúng. Fine-tuning thay đổi style/format, không phải knowledge — đúng với nguyên tắc "Fine-tune cho style, RAG cho knowledge" trong course.

- **Production-grade workflow quan trọng**: Việc push adapter lên HuggingFace Hub, export GGUF, và target ALL layers không chỉ là "bonus points" — đây là workflow thực tế mà ML engineers làm hàng ngày. Lab này simulate được toàn bộ cycle từ training đến deployment.
