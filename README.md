# 🎨 ChromaGen: Full-Parameter Fine-Tuning of TinyLlama for Color-to-Hex Generation

A **full-parameter fine-tuning** project designed to transform **TinyLlama** into a specialized design assistant that converts descriptive, natural-language color prompts into accurate **Hexadecimal color codes** with concise visual descriptions.

## 📊 Before vs. After Fine-Tuning

Without task-specific fine-tuning or strict system prompting, base chat models often hallucinate context based on keywords in the prompt (e.g., interpreting *"tomato"* as a request for a cooking recipe). After full-parameter fine-tuning on a curated color-description dataset, the model strictly adheres to the desired output format.

### Input Prompt

```
Bright ripe tomato red

```

### ❌ BEFORE Fine-Tuning (Base Model Output)

The base model completely misunderstood the intent, hallucinating a conversational follow-up and generating a cherry tomato tart recipe.

```
[
  {
    "role": "user",
    "content": "Bright ripe tomato red"
  },
  {
    "role": "assistant",
    "content": "Certainly! Here's an updated version of the recipe that includes a pinch of cayenne pepper for some extra heat:\n\nIngredients:\nFor the sauce:\n- 1 tablespoon olive oil\n- 1/2 onion, chopped\n- 3 garlic cloves, minced\n- 1 pint cherry tomatoes, halved\n- 1/4 teaspoon red pepper flakes (optional)\n- 2 cups whole milk\n- 1/2 teaspoon salt\n- 1/4 teaspoon black pepper\n- 1/4 teaspoon cayenne pepper (optional)\n\nFor the crust:\n- 1 cup all-purpose flour\n- 1/2 cup unsalted butter, chilled and cut into small pieces\n- 1/2 cup ice water\n\nFor the filling:\n- 1 pound cherry tomatoes, halved\n- 1/2 cup fresh basil leaves, chopped\n- 1/2 cup fresh parsley leaves, chopped\n- 1/2 cup fresh mint leaves, chopped\n- 1/2 cup heavy cream\n- 2 tablespoons unsalted butter\n- 2 tablespoons fresh lemon juice\n- Salt and pepper, to taste\n\nInstructions:\n\n1. To make the sauce, heat the olive oil in a large skillet over medium heat. Add the onion and garlic and sauté until translucent, about 5 minutes.\n\n2. Add the halved cherry tomatoes, red pepper flakes (if using), whole milk, salt, and black pepper. Bring the mixture to a simmer and cook until the tomatoes are completely broken down and the sauce has thickened to your desired consistency, about 15-20 minutes.\n\n3. Remove the saucepan from the heat and let it cool slightly. Stir in the cayenne pepper (if using) until well combined.\n\n4. Preheat the oven to 400°F.\n\n5. To make the crust, combine the flour, butter, and ice water in a food processor or blender. Pulse until the mixture resembles coarse crumbs.\n\n6. Transfer the crumbs to a bowl and stir in the chopped basil, parsley, and mint.\n\n7. Using your hands, press the mixture together until it forms a dough, being careful not to overwork it.\n\n8. Roll the dough out to about 1/4 inch thick, using a 2-inch round cutter or a glass dipped in flour.\n\n9. Using a spatula or a knife, transfer the dough to a 9-inch tart pan with a removable bottom. Trim off any excess dough.\n\n10. Pour the sauce into the tart pan, pressing it down gently onto the bottom and sides.\n\n11. Bake the tart for 15-20 minutes, until the crust is lightly golden and the filling is bubbling.\n\n12. Remove the tart from the oven and allow it to cool completely before serving.\n\nEnjoy your homemade cherry tomato tomato sauce and delicious cherry tomato tart!"
  }
]

```

### ✅ AFTER Fine-Tuning (Fine-Tuned Model Output)

The fine-tuned model immediately recognizes the domain, generates an accurate Hex code (`#d04440`), and provides a concise summary.

```
Bright ripe tomato red
  -> #d04440 : This is a vibrant, bright shade of red

```

## 🎯 Project Overview

* **Base Model:** TinyLlama

* **Objective:** Map nuanced natural-language color descriptions (moods, objects, aesthetics) to accurate `#RRGGBB` hex codes.

* **Approach:** Full-Parameter Fine-Tuning using standard Hugging Face `transformers` (no LoRA/PEFT, no `trl` or `SFTTrainer`). Every weight in the model is updated directly to maximize task alignment and output formatting consistency.

* **Output Format:** Strict structured output (`-> #HEXCODE : Description`) to make downstream parsing easy for UI/UX tools and design scripts.

## 🗂️ Dataset Format

The model is trained on pairs of descriptive prompts and target hex strings formatted via the tokenizer's chat template (or a lightweight instruction format):

```
{
  "instruction": "Bright ripe tomato red",
  "output": "-> #d04440 : This is a vibrant, bright shade of red"
}

```

> **Note:** Ensure consistent casing and delimiter formatting (`->`, `:`) across the entire dataset so the model learns a deterministic output pattern.

## 🛠️ Tech Stack & Hyperparameters

| Component | Configuration / Library | 
| ----- | ----- | 
| **Base Model** | TinyLlama | 
| **Framework** | PyTorch, `transformers`, `datasets`, `accelerate` | 
| **Training Method** | Full-Parameter Fine-Tuning (all model weights updated) | 
| **Precision** | `bf16` / `fp16` Mixed Precision | 
| **Learning Rate** | `2e-5` (lower LR to prevent catastrophic forgetting) with Cosine Scheduler | 
| **Batch Size** | `4` (with `gradient_accumulation_steps=4`) | 
| **Optimizer** | `adamw_torch_fused` | 
| **Weight Decay** | `0.01` | 
| **Gradient Checkpointing** | Enabled (to reduce VRAM footprint) | 

## 🚀 Quickstart

### 1. Clone & Install Dependencies

```
git clone https://github.com/HimanshuB0810/TinyLlama-ColorDataset---Full-Parameter-Finetuning.git
cd TinyLlama-ColorDataset---Full-Parameter-Finetuning
pip install datasets evaluate transformers[sentencepiece] torch

```

### 2. Run Fine-Tuning

```
python train.py --epochs 3 --batch_size 4 --lr 2e-5

```

### 3. Run Inference

```
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "./output/chromagen-full-ft"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

prompt = "Bright ripe tomato red"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=30, temperature=0.2)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

```

## 🐛 Errors Encountered & Troubleshooting

Below are the key errors faced during the full-parameter fine-tuning workflow and how they were resolved:

### 1. `CUDA out of memory` (OOM)

* **Cause:** Full-parameter fine-tuning stores model weights, gradients, and optimizer states (e.g., AdamW momentum and variance) for **every** parameter in VRAM simultaneously.

* **Fix:**

  * Enabled `gradient_checkpointing=True` to trade a small amount of compute for significantly lower activation memory.

  * Reduced `per_device_train_batch_size` to `2`–`4` and increased `gradient_accumulation_steps` to maintain the effective batch size.

  * Used `bf16=True` (or `fp16=True`) mixed precision training and memory-efficient optimizers like `adamw_torch_fused` or `adafactor`.

### 2. Pad Token Missing / Endless Generation (`eos_token` Misalignment)

* **Cause:** Base LLMs may lack a dedicated `pad_token`, causing batching errors during collation or failing to stop generating after emitting the hex description.

* **Fix:** Explicitly mapped the pad token before training:

```
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

```

Additionally, ensured every training example ended with `tokenizer.eos_token` so the model learns when to stop.

### 3. Catastrophic Forgetting / Loss Divergence

* **Cause:** Using a learning rate that is too high destroys pre-trained language knowledge during full-parameter updates.

* **Fix:** Lowered the learning rate to `2e-5` (or `1e-5`), added a warmup ratio (`warmup_ratio=0.05`), and used cosine learning rate decay.

### 4. Causal LM Label Alignment / Loss Calculation Issues

* **Cause:** When fine-tuning directly with `transformers` (`Trainer` or a custom PyTorch loop), passing unmasked padding tokens into `labels` can distort the loss calculation.

* **Fix:** Used `DataCollatorForLanguageModeling` (with `mlm=False`) or manually masked padding token indices with `-100` in `labels` so padding tokens are ignored by Cross-Entropy loss.

## 📈 Future Improvements

* **Expanded Dataset:** Include more cultural, artistic, and gradient color terms (e.g., *"90s vaporwave sunset"*, *"oxidized copper"*).

* **Color Evaluation Metric:** Compute perceptual color distance ($\Delta E$ in CIELAB space) between predicted and ground-truth hex codes instead of relying solely on text loss.

* **GGUF Export:** Quantize the fine-tuned model to GGUF format for fast local inference using `llama.cpp` or Ollama.

* **Web Demo:** Build a Gradio/Streamlit app that renders the predicted hex code as a live color swatch.

## 