from stretch.perception.encoders.siglip_encoder import MaskSiglipEncoder
from stretch.perception.encoders.dinov3_encoder import Dinov3Encoder
import torch
import numpy as np
from PIL import Image
from typing import Union

class SiglipDinoEncoder:
    def __init__(self, siglip_version = "so400m", dinov3_version = "dinov3_vith16plus", device = None, siglip_feature_matching_threshold = 0.14, dinov3_feature_matching_threshold = 0.14):
        self.siglip_encoder = MaskSiglipEncoder(version=siglip_version, feature_matching_threshold=siglip_feature_matching_threshold, device=device)
        self.dinov3_encoder = Dinov3Encoder(version=dinov3_version, feature_matching_threshold=dinov3_feature_matching_threshold, device=device)
        self.device = device
        self.siglip_feature_matching_threshold = siglip_feature_matching_threshold
        self.dinov3_feature_matching_threshold = dinov3_feature_matching_threshold

    def encode_image(self, image: Union[torch.tensor, np.ndarray, Image.Image]):
        siglip_features = self.siglip_encoder.encode_image(image)
        dinov3_features = self.dinov3_encoder.encode_image(image)
        return siglip_features, dinov3_features

    def extract_per_pixel_features(self, image: Union[torch.tensor, np.ndarray, Image.Image], image_shape = (360, 270)):
        siglip_features = self.siglip_encoder.run_mask_siglip(image, image_shape)[1].squeeze(0).cpu()
        dinov3_features = self.dinov3_encoder.extract_per_pixel_features(image, image_shape)
        return siglip_features, dinov3_features

if __name__ == "__main__":
    encoder = SiglipDinoEncoder()
    image = Image.open("apple.jpg")
    image = torch.from_numpy(np.array(image))
    print(image.shape)
    siglip_feature, dinov3_feature = encoder.encode_image(image)
    siglip_feature = siglip_feature.cpu().squeeze()
    dinov3_feature = dinov3_feature.cpu()
    print(siglip_feature.shape)
    print(dinov3_feature.shape)

    siglip_feature = encoder.siglip_encoder.encode_text("human hand").cpu().squeeze()

    image = Image.open("rgb.jpg")
    image = torch.from_numpy(np.array(image))
    siglip_features, dinov3_features = encoder.extract_per_pixel_features(image, (360, 270))
    siglip_features = siglip_features.cpu()
    dinov3_features = dinov3_features.cpu()
    print(siglip_features.shape)
    print(dinov3_features.shape)
    
    sim = (siglip_features @ siglip_feature).squeeze()
    sim = sim.cpu().numpy()

    print(siglip_features.norm(dim = -1), siglip_feature.norm(dim = -1))

    from matplotlib import pyplot as plt
    print(sim.min(), sim.max())
    plt.imshow(sim)
    plt.savefig("siglip_sim.png")
    plt.close()

    sim = (dinov3_features @ dinov3_feature).squeeze()
    sim = sim.cpu().numpy()
    print(sim.min(), sim.max())
    plt.imshow(sim)
    plt.savefig("dinov3_sim.png")
    plt.close()
    