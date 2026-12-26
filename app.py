"""Minimal Gradio interface for the fine-tuned ChromaGen checkpoint."""

import html
import os

import gradio as gr

from chromagen import extract_hex, generate_color, load_model

MODEL_PATH = os.environ.get("CHROMAGEN_MODEL_PATH", "./checkpoints/chromagen-full-ft")
tokenizer, model = load_model(MODEL_PATH)


def predict(description: str):
    raw_output = generate_color(description, tokenizer, model)
    hex_code = extract_hex(raw_output)

    if hex_code:
        swatch = (
            '<div style="display:flex;align-items:center;gap:14px;padding:14px;'
            'border:1px solid #d1d5db;border-radius:12px">'
            f'<div style="width:76px;height:76px;border-radius:10px;'
            f'background:{hex_code};border:1px solid #9ca3af"></div>'
            f'<div><strong>{hex_code}</strong><br><span>Generated RGB color</span></div></div>'
        )
    else:
        swatch = (
            '<div style="padding:12px;border:1px solid #d97706;border-radius:10px">'
            'The model did not return a recognizable six-digit RGB or eight-digit RGBA HEX value. '
            'Inspect the raw completion below.</div>'
        )

    return raw_output, swatch


with gr.Blocks(title="ChromaGen — Color to HEX") as demo:
    gr.Markdown(
        "# ChromaGen\n"
        "### Translate natural-language color descriptions into HEX codes\n"
        "This interface runs the locally supplied fine-tuned TinyLlama checkpoint."
    )
    prompt = gr.Textbox(
        label="Describe a color",
        placeholder="e.g. A deep, calm ocean blue at dusk",
        lines=2,
    )
    run = gr.Button("Generate color", variant="primary")
    raw = gr.Textbox(label="Model output", interactive=False)
    swatch = gr.HTML(label="Color preview")
    run.click(predict, inputs=prompt, outputs=[raw, swatch])
    prompt.submit(predict, inputs=prompt, outputs=[raw, swatch])
    gr.Examples(
        examples=[
            ["A deep, calm ocean blue at dusk"],
            ["Bright ripe tomato red"],
            ["A warm off-white like aged parchment"],
        ],
        inputs=prompt,
    )

if __name__ == "__main__":
    demo.launch()
