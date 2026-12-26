# ChromaGen: Full-Parameter Fine-Tuning of TinyLlama for Color-to-HEX Generation

ChromaGen adapts **TinyLlama-1.1B-Chat-v1.0** to translate natural-language color descriptions into six-digit RGB hexadecimal codes. The repository contains the original training notebook, a small inference interface, and an evaluation utility.

> **Checkpoint note:** Model weights are not stored in this repository. The Gradio demo and evaluation script require the fine-tuned checkpoint produced by the notebook. They will not substitute the original base model.

## Project at a glance

- **Base model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Dataset:** [burkelibbey/colors](https://huggingface.co/datasets/burkelibbey/colors)
- **Training method:** Full-parameter fine-tuning with Hugging Face Transformers `Trainer`; this notebook does not use LoRA, PEFT, TRL, or `SFTTrainer`.
- **Task:** Map a color description to an RGB HEX value.
- **Notebook:** [TinyLlama&ColorDataset.ipynb](./TinyLlama%26ColorDataset.ipynb)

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

Other notebook examples include ocean blue, summer grass green, campfire orange, and parchment off-white. Generated values are model predictions, not guaranteed exact color matches.

## Repository structure

```text
.
├── TinyLlama&ColorDataset.ipynb   # Original end-to-end Colab notebook
├── chromagen.py                  # Shared model loading, inference, HEX parsing, color metrics
├── app.py                        # Gradio inference demo
├── evaluate.py                   # Held-out evaluation utility
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Reproduce the fine-tuning experiment

The training workflow currently lives in the notebook, not in a standalone `train.py` script.

1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime with sufficient memory.
3. Run the cells in order. The notebook loads the dataset, applies TinyLlama's chat template, tokenizes the examples, and trains with `transformers.Trainer`.
4. The notebook saves the fine-tuned model and tokenizer to:

   ```text
   /content/drive/MyDrive/TinyLlama_Color_Final
   ```

5. Download that directory or copy it to a machine/runtime where you want to run inference.

### Training configuration used in the notebook

| Parameter | Notebook value |
|---|---:|
| Epochs | 1 |
| Learning rate | `1e-5` |
| Scheduler | Cosine |
| Per-device batch size | 8 |
| Gradient accumulation | 4 |
| Effective batch size per device | 32 |
| Weight decay | 0.01 |
| Gradient checkpointing | Enabled |
| Optimizer | `adamw_bnb_8bit` |
| FP16 flag in TrainingArguments | False |
| Gradient clipping | 0.3 |

These values describe the current notebook; they are not a claim that this configuration is optimal for every GPU/runtime.

## 2. Install dependencies

Use a Python environment with a PyTorch build appropriate for your hardware. For GPU inference, install the CUDA-compatible PyTorch build recommended by the [official PyTorch selector](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/HimanshuB0810/TinyLlama-ColorDataset---Full-Parameter-Finetuning.git
cd TinyLlama-ColorDataset---Full-Parameter-Finetuning

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Run the Gradio demo

Place the fine-tuned checkpoint directory on your machine. It must contain the model and tokenizer files written by `trainer.save_model()` and `tokenizer.save_pretrained()`.

Set the environment variable to that directory:

```bash
export CHROMAGEN_MODEL_PATH="/absolute/path/to/TinyLlama_Color_Final"
python app.py
```

Open the local URL printed by Gradio. Enter a description such as:

- `A deep, calm ocean blue at dusk`
- `Bright ripe tomato red`
- `A warm off-white like aged parchment`

The interface displays the raw model completion and renders a swatch only when it finds a valid six-digit `#RRGGBB` code. If the model emits an invalid code, the raw completion remains visible for inspection.

## 4. Evaluate on a held-out set

The notebook currently trains on the dataset's `train` split and does not establish a held-out benchmark. Do not report evaluation scores until you have prepared examples that were excluded from training.

Create a JSONL file with one example per line:

```json
{"description": "A deep ocean blue at dusk", "color": "#123456"}
{"description": "A soft pale mint green", "color": "#AABBCC"}
```

The values above illustrate the file format only; they are not benchmark data.

Run:

```bash
export CHROMAGEN_MODEL_PATH="/absolute/path/to/TinyLlama_Color_Final"
python evaluate.py --data path/to/held_out.jsonl
```

The script reports:

- **Valid HEX rate:** fraction of outputs containing a valid six-digit RGB code.
- **Exact HEX accuracy:** fraction of predictions exactly matching the reference code.
- **Mean Delta-E 1976:** average Euclidean distance in CIELAB for valid predictions. Lower is closer; this is a basic perceptual-distance metric, not Delta-E 2000.

Use a genuinely held-out set and keep it separate from training data. Exact-match accuracy and perceptual distance measure different aspects of output quality.

## Implementation notes

- The notebook formats each dataset example as a user message containing the color description and an assistant message containing the dataset's color value.
- Inference uses the same tokenizer chat template and greedy decoding (`do_sample=False`).
- The inference helper validates six-digit HEX strings instead of truncating malformed outputs.
- The model checkpoint is intentionally excluded from Git because model weights are large. Upload it to a model registry such as Hugging Face Hub if you want to distribute it.

## Limitations and next steps

- Build and document a true train/validation/test split before publishing benchmark claims.
- Compare the base and fine-tuned checkpoints on the same held-out prompts.
- Investigate malformed or incomplete HEX generations and report failure cases.
- Consider publishing the fine-tuned checkpoint and adding a hosted demo after confirming the model card, license, and deployment requirements.

## Tech stack

Python · PyTorch · Hugging Face Transformers · Datasets · Accelerate · BitsAndBytes · Gradio
