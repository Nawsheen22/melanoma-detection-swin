"""Run the model on every image in test_images/ and compare with the label in the filename."""
from pathlib import Path

from PIL import Image

from model_utils import CLASS_NAMES, grad_cam, load_model, predict, preprocess

ROOT = Path(__file__).parent
IMAGES_DIR = ROOT / "test_images" / "test_images"

model = load_model(ROOT / "swin_s_melanoma.pth")

paths = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
correct = 0
print(f"{'image':<18}{'true':<11}{'predicted':<11}{'confidence':>10}  ok")
for p in paths:
    true = p.stem.split("_")[0]
    x = preprocess(Image.open(p))
    pred, probs = predict(model, x)
    grad_cam(model, x)  # make sure Grad-CAM runs on every image too
    ok = CLASS_NAMES[pred] == true
    correct += ok
    print(f"{p.name:<18}{true:<11}{CLASS_NAMES[pred]:<11}{probs[pred]:>9.2%}  {'yes' if ok else 'NO'}")
print(f"\n{correct}/{len(paths)} correct")
