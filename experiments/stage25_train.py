"""25.3–25.6. Пилот на трёх днях, выбор эпохи по tune дня 27."""
import argparse
import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from inference.mlp import ResidualBlock
from .stage25 import OUT, DATA, metrics
from .stage14_train import VARIANTS

BLOCKS = OUT/"blocks"
BASE = json.loads((DATA/"final_ranker/columns.json").read_text())
EXTRA = VARIANTS["all"]
MODES = ("residual", "behavior", "lambda", "dcn", "clusters")


class CrossNet(nn.Module):
    """Два полносвязных cross-слоя DCN V2, параллельно с глубокой веткой."""
    def __init__(self, width):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(width,128), ResidualBlock(128), nn.LayerNorm(128))
        self.output = nn.Linear(width+128,1)

    def forward(self, x):
        cross = x
        for layer in self.cross:
            cross = cross + x * layer(cross)
        return self.output(torch.cat([cross, self.deep(x)],dim=1))


def network(mode):
    width = 115 + (2*len(EXTRA) if mode=="behavior" else 0)
    if mode=="dcn":
        return CrossNet(width)
    return nn.Sequential(nn.Linear(width,128),ResidualBlock(128),ResidualBlock(128),
                         nn.LayerNorm(128),nn.Linear(128,1))


def prepare_stats(train):
    # Первые 55 признаков используют ту же статистику, что и в Colab.
    params = json.loads((DATA/"final_ranker/preprocessing.json").read_text())
    sums = np.zeros((3,len(EXTRA)))
    for path in train:
        a = pd.read_parquet(path,columns=EXTRA,use_threads=False).to_numpy(dtype="float64")
        x = np.sign(a)*np.log1p(np.abs(a))
        sums[0] += np.isfinite(x).sum(0)
        sums[1] += np.nansum(x,axis=0)
        sums[2] += np.nansum(x*x,axis=0)
    count = sums[0].clip(min=1)
    mean = sums[1]/count
    sd = np.sqrt(np.maximum(0,sums[2]/count-mean**2))
    params.update(extra_mean=mean.tolist(),extra_std=np.where(sd>1e-4,sd,1.).tolist(),extra=EXTRA)
    return params


def inputs(frame, stats, behavior):
    def scaled(cols, prefix):
        x = torch.from_numpy(frame[cols].to_numpy(dtype="float32",copy=True))
        values = x.sign()*x.abs().log1p()
        norm = (values-torch.tensor(stats[prefix+"mean"]))/torch.tensor(stats[prefix+"std"])
        return norm.nan_to_num(nan=0.), x.isnan().float()
    r = torch.from_numpy(frame[[BASE[i] for i in stats["rank_idx"]]].to_numpy(dtype="float32",copy=True))
    parts = [*scaled(BASE,""),torch.where(r>0,1/r,0)]
    if behavior:
        parts.extend(scaled(EXTRA,"extra_"))
    return torch.cat(parts,dim=1).half().float()


def objective(score, target, counts, totals, use_lambda):
    # Дополняем только логиты до ширины самого длинного запроса.
    col = np.arange(counts.max())
    valid = col < counts[:,None]
    idx = np.where(valid,counts.cumsum()[:,None]-counts[:,None]+col,0)
    idx = torch.as_tensor(idx,device=score.device)
    mask = torch.as_tensor(valid,device=score.device)
    logits = score[idx].masked_fill(~mask,-1e9)
    y = target[idx].masked_fill(~mask,0)
    if not use_lambda:
        return (-(y*logits.log_softmax(1)).sum(1)/y.sum(1)).mean()
    # Только пары с ненулевой разницей NDCG@10. Если оба ниже десятки, вес нулевой.
    discount = 1/np.log2(np.arange(2,12))
    ideal = np.r_[0.,discount.cumsum()][np.minimum(totals,10)]
    with torch.no_grad():
        ranks = logits.argsort(dim=1,descending=True).argsort(dim=1)
        d = score.new_tensor(np.r_[discount,0])[ranks.clamp(max=10)]
        group, pos = torch.where(y>0)
        weights = (d[group,pos,None]-d[group]).abs()/score.new_tensor(ideal)[group,None]
        weights *= (y[group]==0) & mask[group]
    return (weights*F.softplus(logits[group]-logits[group,pos,None])).sum()/len(counts)


def train_block(model, opt, mode, frame, stats, device):
    x = inputs(frame,stats,mode=="behavior")
    target = torch.tensor(frame.target.to_numpy(),dtype=torch.float32)
    _,starts,counts = np.unique(frame.request_id,return_index=True,return_counts=True)
    totals = frame.n_targets.to_numpy()[starts]
    losses = []
    for j in range(0,len(counts),128):
        sizes = counts[j:j+128]
        sl = slice(starts[j],starts[j]+sizes.sum())
        opt.zero_grad(set_to_none=True)
        s = model(x[sl].to(device)).flatten()
        loss = objective(s,target[sl].to(device),sizes,totals[j:j+128],mode=="lambda")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


@torch.no_grad()
def validate(models, mode, paths, stats, device):
    for model in models:
        model.eval()
    parts = []
    for path in paths:
        f = pd.read_parquet(path,use_threads=False)
        x = inputs(f,stats,mode=="behavior")
        pred = np.empty(len(f))
        for i,model in enumerate(models):
            where = np.flatnonzero(f.cluster_1.to_numpy()==i) if len(models)>1 else np.arange(len(f))
            for ix in np.array_split(where,len(where)//32768+1):
                if len(ix):
                    pred[ix] = model(x[ix].to(device)).flatten().cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Некорректный скор")
        ids,start = np.unique(f.request_id,return_index=True)
        ndcg,recall = metrics(pred,start,f.target.to_numpy(),f.n_targets.to_numpy()[start])
        parts.append(pd.DataFrame({"NDCG@10":ndcg,"Recall@100":recall},index=ids))
    return pd.concat(parts,verify_integrity=True)


def run(mode, train, valid, stats, split, device, smoke):
    torch.manual_seed(42)
    folder = OUT/("smoke" if smoke else "pilot")/mode
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"result.json").exists() and not smoke:
        return
    models = [network(mode).to(device) for _ in range(2 if mode=="clusters" else 1)]
    if mode=="lambda":
        # Начинаем с хорошей десятки, чтобы пары с весом ΔNDCG были информативны.
        path = DATA/"final_ranker/residual_seed42.pt"
        models[0].load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    opts = [torch.optim.AdamW(m.parameters(),lr=.0001 if mode=="lambda" else .001) for m in models]
    best = -np.inf
    for epoch in range(1,2 if smoke else 3):
        losses = []
        for m in models:
            m.train()
        for j,path in enumerate(np.random.default_rng(42+epoch).permutation(train)):
            f = pd.read_parquet(path,use_threads=False)
            for i,(m,opt) in enumerate(zip(models,opts)):
                subset = f[f.cluster_1==i] if mode=="clusters" else f
                if len(subset):
                    loss = train_block(m,opt,mode,subset,stats,device)
                    if not np.isfinite(loss):
                        raise ValueError(f"{mode}: loss")
                    losses.append(loss)
            if j%50==0:
                print(mode,epoch,j,len(train),np.mean(losses),flush=True)
        data = validate(models,mode,valid,stats,device)
        if smoke:
            print(mode,device,"OK",len(data))
            return
        assert set(data.index)==set(split.index)
        tune = data.loc[split[split].index,"NDCG@10"].mean()
        print(mode,epoch,"tune",tune,flush=True)
        if tune>best:
            best = tune
            best_epoch = epoch
            data.to_parquet(folder/"metrics.parquet")
            torch.save([m.state_dict() for m in models],folder/"models.pt")
    data = pd.read_parquet(folder/"metrics.parquet")
    result = dict(mode=mode,epoch=best_epoch,tune=best,check=data.loc[split[~split].index,"NDCG@10"].mean(),**data.mean().to_dict())
    print(result,flush=True)
    (folder/"result.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device",default="cpu",choices=["mps","cpu","cuda"])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--modes",nargs="+",default=MODES,choices=MODES)
    args = p.parse_args()
    torch.set_num_threads(2)
    train = sorted(BLOCKS.glob("2[456]-*.parquet"))
    valid = sorted(BLOCKS.glob("27-*.parquet"))
    if args.smoke:
        train = train[:2]
        valid = train
    else:
        assert (BLOCKS/"ready").exists()
    with ZipFile(DATA/"mlp_final.zip") as z:
        split = pd.read_csv(BytesIO(z.read("split.csv")),index_col=0).tune
    stats = prepare_stats(train)
    if not args.smoke:
        (OUT/"stats.json").write_text(json.dumps(stats))
    for mode in args.modes:
        run(mode,train,valid,stats,split,args.device,args.smoke)
