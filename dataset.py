from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class RangoliDataset(Dataset):
    def __init__(self, root, image_size=64):
        extensions={".jpg",".jpeg",".png",".webp",".bmp"}
        self.paths=sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in extensions)
        if not self.paths: raise FileNotFoundError(f"No images found below {root}")
        self.transform=transforms.Compose([transforms.Resize(image_size),transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),transforms.RandomRotation(8),transforms.ToTensor(),
            transforms.Normalize((.5,.5,.5),(.5,.5,.5))])
    def __len__(self): return len(self.paths)
    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image: return self.transform(image.convert("RGB"))
