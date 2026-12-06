"""Gradio UI for the EuroSAT land-use classifier (PyTorch CNN + Gemini).
Run:  python app.py      (needs satcnn_final.pt and classes.json from the notebook)
Optional: set GEMINI_API_KEY in your environment to enable the Gemini comparison."""
import os, io, json, torch, torch.nn as nn, torch.nn.functional as F
import gradio as gr
from torchvision import transforms

CLASSES = json.load(open("classes.json"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SatCNN(nn.Module):
    def __init__(self, n_classes=10, dropout=0.4):
        super().__init__()
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, n_classes))
    def forward(self, x): return self.classifier(self.pool(self.features(x)))

model = SatCNN(len(CLASSES)).to(DEVICE)
model.load_state_dict(torch.load("satcnn_final.pt", map_location=DEVICE)); model.eval()
tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

GEMINI_MODEL = "gemini-flash-latest"
def ask_gemini(img):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    buf = io.BytesIO(); img.convert("RGB").resize((256, 256)).save(buf, format="PNG")
    prompt = ("This is a 64x64 Sentinel-2 satellite image patch. Classify it into exactly one of: "
              + ", ".join(CLASSES) + '. Reply ONLY with JSON: {"label": "<class>", "reason": "<one sentence>"}')
    r = client.models.generate_content(model=GEMINI_MODEL,
        contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"), prompt])
    return json.loads(r.text.strip().replace("```json", "").replace("```", "").strip())

def predict(img, use_ai):
    if img is None: return {}, "Upload an image first."
    with torch.no_grad():
        p = F.softmax(model(tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)), dim=1)[0].cpu().numpy()
    probs = {CLASSES[i]: float(p[i]) for i in range(len(CLASSES))}
    txt = "Gemini disabled."
    if use_ai:
        try:
            d = ask_gemini(img); txt = f"Gemini says: {d['label']}\nReason: {d['reason']}"
        except Exception as e: txt = f"Gemini unavailable: {e}"
    return probs, txt

demo = gr.Interface(fn=predict,
    inputs=[gr.Image(type="pil", label="Satellite image patch"), gr.Checkbox(label="Also ask Gemini", value=False)],
    outputs=[gr.Label(num_top_classes=5, label="CNN prediction"), gr.Textbox(label="Gemini's opinion")],
    title="EuroSAT Land-Use Classifier (PyTorch CNN + Gemini)",
    description="Upload a 64x64 satellite patch (e.g. from EuroSAT). The CNN predicts one of 10 land-use classes.")

if __name__ == "__main__":
    demo.launch()
