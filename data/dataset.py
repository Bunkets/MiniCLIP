import os
import json
import random
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import clip


class COCOCaptionDataset(Dataset):
    def __init__(self, image_dir, captions_file, transform=None):
        self.image_dir = image_dir
        self.transform = transform

        with open(captions_file, 'r') as f:
            data = json.load(f)

        # image_id -> file_name
        self.id_to_filename = {
            img['id']: img['file_name']
            for img in data['images']
        }

        # image_id -> list of captions
        self.id_to_captions = {}
        for ann in data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.id_to_captions:
                self.id_to_captions[img_id] = []
            self.id_to_captions[img_id].append(ann['caption'])

        self.image_ids = list(self.id_to_captions.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        filename = self.id_to_filename[image_id]
        path = os.path.join(self.image_dir, filename)
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # randomly sample one of the 5 captions
        caption = random.choice(self.id_to_captions[image_id])
        token_ids = clip.tokenize([caption], truncate=True).squeeze(0)

        return image, token_ids


def get_transform():
    return T.Compose([
        T.Resize(224),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
