"""The models: pretrained ResNet-18, MobileNetV2, and ViT with a 10-class output."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv

from src.data import IMAGENETTE_TO_IN1K

ARCHS = {
    "resnet18": (tv.models.resnet18, tv.models.ResNet18_Weights.IMAGENET1K_V1),
    "mobilenet_v2": (tv.models.mobilenet_v2, tv.models.MobileNet_V2_Weights.IMAGENET1K_V1),
    "vit_b_16": (tv.models.vit_b_16, tv.models.ViT_B_16_Weights.IMAGENET1K_V1),
}


class Restrict(nn.Module):
    """Baseline A: the untouched 1000-class model, keeping only the 10 Imagenette outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("keep", torch.tensor(IMAGENETTE_TO_IN1K))

    def forward(self, x):
        return self.model(x)[:, self.keep]


def build(arch, setup, pretrained=True):
    """setup is "zeroshot" (baseline A), "clean" (baseline B) or "comp_aug" (the method)."""
    ctor, weights = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    if pretrained:
        names = weights.meta["categories"]
        print("Class check (these must be the 10 Imagenette classes):",
              [names[i] for i in IMAGENETTE_TO_IN1K])
    if setup == "zeroshot":
        return Restrict(model)
    # New 10-class output layer. Everything else starts from the ImageNet weights.
    if arch == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, 10)
    elif arch == "mobilenet_v2":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    elif arch.startswith("vit"):
        model.heads.head = nn.Linear(model.heads.head.in_features, 10)
    return model


class GradCAM:
    """Compute Grad-CAM heatmaps for CNN/ViT architectures in pure PyTorch."""

    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer

        # Unwrap Restrict wrapper if present
        actual_model = model.model if hasattr(model, "model") else model

        if self.target_layer is None:
            if hasattr(actual_model, "layer4"):  # ResNet
                self.target_layer = actual_model.layer4[-1]
            elif hasattr(actual_model, "features"):  # MobileNetV2
                self.target_layer = actual_model.features[-1]
            elif hasattr(actual_model, "encoder"):  # ViT
                self.target_layer = actual_model.encoder.layers[-1].ln_1

        self.gradients = None
        self.activations = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        if self.target_layer is not None:
            self._handles.append(self.target_layer.register_forward_hook(forward_hook))
            self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def generate(self, input_tensor, target_class=None):
        """Generate normalized [0, 1] heatmap for input_tensor (1, 3, H, W)."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        loss = output[0, target_class]
        loss.backward()

        if self.gradients is None or self.activations is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)

        if self.activations.dim() == 4:  # CNN feature map: (1, C, H, W)
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()
        else:  # ViT tokens: (1, seq_len, embed_dim)
            # Exclude class token if present
            grads = self.gradients[:, 1:, :] if self.gradients.shape[1] > 1 else self.gradients
            acts = self.activations[:, 1:, :] if self.activations.shape[1] > 1 else self.activations
            weights = grads.mean(dim=1, keepdim=True)
            cam = torch.relu((weights * acts).sum(dim=-1)).squeeze().cpu().numpy()
            side = int(math.isqrt(len(cam))) if 'math' in globals() else int(np.sqrt(len(cam)))
            if side * side == len(cam):
                cam = cam.reshape(side, side)
                cam = torch.tensor(cam)[None, None, :, :]
                cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
                cam = cam.squeeze().numpy()
            else:
                cam = np.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)
