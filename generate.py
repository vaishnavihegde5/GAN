import argparse, torch
from torchvision.utils import save_image
from models import Generator
p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--count",type=int,default=64);p.add_argument("--out",default="generated-kolams.png");a=p.parse_args()
device="cuda" if torch.cuda.is_available() else "cpu";state=torch.load(a.checkpoint,map_location=device)
model=Generator(state["latent_dim"]).to(device);model.load_state_dict(state["generator"]);model.eval()
with torch.no_grad(): images=model(torch.randn(a.count,state["latent_dim"],1,1,device=device))
save_image(images,a.out,nrow=8,normalize=True,value_range=(-1,1))
