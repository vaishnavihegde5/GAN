import argparse, random
from pathlib import Path
import torch
from torch import autograd
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from dataset import RangoliDataset
from models import Generator, Critic

def penalty(critic, real, fake, device):
    alpha=torch.rand(real.size(0),1,1,1,device=device)
    mixed=(alpha*real+(1-alpha)*fake).requires_grad_(True)
    grads=autograd.grad(critic(mixed),mixed,torch.ones(real.size(0),device=device),create_graph=True)[0]
    return ((grads.flatten(1).norm(2,dim=1)-1)**2).mean()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--epochs",type=int,default=150);p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--latent-dim",type=int,default=128);p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--n-critic",type=int,default=5)
    p.add_argument("--lambda-gp",type=float,default=10);p.add_argument("--workers",type=int,default=2);p.add_argument("--seed",type=int,default=42);p.add_argument("--out",default="runs/kolam-wgan-gp")
    args=p.parse_args();random.seed(args.seed);torch.manual_seed(args.seed)
    device="cuda" if torch.cuda.is_available() else "cpu";out=Path(args.out);(out/"samples").mkdir(parents=True,exist_ok=True)
    ds=RangoliDataset(args.data);loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=device=="cuda",drop_last=True)
    gen,critic=Generator(args.latent_dim).to(device),Critic().to(device);opt_g=Adam(gen.parameters(),lr=args.lr,betas=(0,.9));opt_c=Adam(critic.parameters(),lr=args.lr,betas=(0,.9))
    fixed=torch.randn(64,args.latent_dim,1,1,device=device);print(f"Training {len(ds)} images on {device}")
    for epoch in range(1,args.epochs+1):
        for step,real in enumerate(loader,1):
            real=real.to(device)
            for _ in range(args.n_critic):
                fake=gen(torch.randn(real.size(0),args.latent_dim,1,1,device=device)).detach()
                loss_c=critic(fake).mean()-critic(real).mean()+args.lambda_gp*penalty(critic,real,fake,device)
                opt_c.zero_grad(set_to_none=True);loss_c.backward();opt_c.step()
            loss_g=-critic(gen(torch.randn(real.size(0),args.latent_dim,1,1,device=device))).mean()
            opt_g.zero_grad(set_to_none=True);loss_g.backward();opt_g.step()
            if step%50==0: print(f"epoch {epoch:03d} step {step:04d} critic={loss_c.item():.3f} generator={loss_g.item():.3f}")
        gen.eval()
        with torch.no_grad(): save_image(gen(fixed),out/"samples"/f"epoch-{epoch:03d}.png",nrow=8,normalize=True,value_range=(-1,1))
        gen.train();torch.save({"epoch":epoch,"generator":gen.state_dict(),"critic":critic.state_dict(),"latent_dim":args.latent_dim},out/"checkpoint.pt")
if __name__=="__main__": main()
