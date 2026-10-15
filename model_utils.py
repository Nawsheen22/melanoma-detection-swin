"""Model definition, preprocessing and Grad-CAM, taken from swim-small.ipynb."""
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import swin_s

CLASS_NAMES = ["benign", "malignant"]  # ImageFolder order: 0 = benign, 1 = malignant
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

test_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ========================
# Swin Small melanoma model (same as notebook, but weights=None:
# the fine-tuned state_dict is loaded afterwards, so no ImageNet download)
# ========================
class SwinSmallMelanoma(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        base = swin_s(weights=None)

        in_features = base.head.in_features
        base.head = nn.Linear(in_features, num_classes)

        self.features = base.features   # [B, H, W, C]
        self.norm = base.norm
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = base.head

        self.gradients = None

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x):
        x = self.features(x)
        x = self.norm(x)              # [B, H, W, C]
        x = x.permute(0, 3, 1, 2)     # [B, C, H, W]

        # Register hook only when gradients are tracked
        if x.requires_grad:
            x.register_hook(self.activations_hook)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def get_activations_gradient(self):
        return self.gradients

    def get_activations(self, x):
        x = self.features(x)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return x


def load_model(weights_path):
    model = SwinSmallMelanoma(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def preprocess(pil_img):
    """PIL image -> normalized [1, 3, 224, 224] tensor."""
    return test_tfms(pil_img.convert("RGB")).unsqueeze(0)


def predict(model, input_tensor):
    """Returns (pred_class, probs) with probs = softmax over [benign, malignant]."""
    with torch.no_grad():
        probs = torch.softmax(model(input_tensor), dim=1)[0].numpy()
    return int(probs.argmax()), probs


def denormalize(img_tensor):
    img = img_tensor.clone()
    img = img * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    return img


def grad_cam(model, input_tensor):
    """Grad-CAM for Swin-S, as in the notebook. Returns (overlay, heatmap_color), both RGB float/uint8 224x224."""
    model.eval()
    model.zero_grad()
    outputs = model(input_tensor)
    pred_class = outputs.argmax(1).item()
    score = outputs[0, pred_class]
    score.backward()

    gradients = model.get_activations_gradient()               # [1, C, H, W]
    pooled_gradients = gradients.mean(dim=[0, 2, 3])           # [C]
    with torch.no_grad():
        activations = model.get_activations(input_tensor)      # [1, C, H, W]

    for i in range(activations.shape[1]):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = activations.mean(dim=1).squeeze()
    heatmap = torch.relu(heatmap)
    heatmap /= heatmap.max().clamp(min=1e-8)
    heatmap_np = heatmap.cpu().numpy()

    img_denorm = denormalize(input_tensor[0])
    img_np = np.clip(img_denorm.permute(1, 2, 0).cpu().numpy(), 0, 1)

    h, w = img_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap_np, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = heatmap_color.astype(np.float32) / 255 * 0.4 + img_np
    overlay /= overlay.max()

    return overlay, heatmap_color
