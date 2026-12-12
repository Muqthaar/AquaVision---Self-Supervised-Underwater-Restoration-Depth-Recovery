"""Gradio demo. Edit CKPT and SIZE to match the run you trained (SIZE = the --image_size you used)."""
import numpy as np
from PIL import Image
import torch
from visualize import load_model, predict

CKPT = "/content/drive/MyDrive/AquaVision/checkpoints/restore_base_best.pt"   # <-- the one checkpoint you evaluated
SIZE = 128                                                                    # <-- must equal training --image_size

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run(image):
    img = np.array(image.convert("RGB").resize((SIZE, SIZE))).astype(np.float32) / 255.0
    d, restored = predict(MODEL, img, device)
    return d, restored

if __name__ == "__main__":
    import gradio as gr
    MODEL = load_model(CKPT, device)
    gr.Interface(fn=run, inputs=gr.Image(type="pil", label="Underwater photo"),
                 outputs=[gr.Image(label="Predicted disparity (relative, not metres)"), gr.Image(label="Restored image")],
                 title="AquaVision").launch(share=True)
