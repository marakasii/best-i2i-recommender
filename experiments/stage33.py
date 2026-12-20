"""33.2–33.7. Ранжирование готовых сотен. Для обучения достаточно NumPy и PyTorch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_day(root, day, limit=None):
    folder = root/str(day)
    parts = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as z:
            parts.append(dict(z))
        if limit and sum(len(p["y"]) for p in parts)>=limit:
            break
    data = {k:np.concatenate([p[k] for p in parts])[:limit] for k in parts[0]}
    n = len(data["y"])
    if len(np.unique(data["request"])) != n or (not limit and n != int((folder/"ready").read_text())):
        raise ValueError(f"День {day} неполный или есть дубли")
    if np.any((data["y"]==1).sum(1)>data["total"]) or np.any(data["total"]<=0):
        raise ValueError("Проверь метки")
    return data


def ndcg(score, data):
    # IDCG учитывает все цели запроса, включая те, что не попали в сотню.
    y = data["y"]
    if not np.isfinite(score[y>=0]).all():
        raise ValueError("Некорректные оценки")
    order = np.argsort(-np.where(y>=0, score, -np.inf), axis=1, kind="stable")[:, :10]
    hits = np.take_along_axis(y.clip(min=0), order, axis=1)
    w = 1/np.log2(2+np.arange(10))
    return (hits*w[:hits.shape[1]]).sum(1)/w.cumsum()[np.minimum(data["total"],10)-1]


def standardize(score, valid):
    x = np.where(valid, score, np.nan).astype(np.float64)
    return np.nan_to_num((x-np.nanmean(x,1,keepdims=True))/np.maximum(np.nanstd(x,1,keepdims=True),1e-7))


def stats(train):
    # Только дни обучения, без строк дополнения и без пропущенных значений.
    size = train["x"].shape[-1]
    count, sums, squares = np.zeros((3,size))
    for i in range(0,len(train["x"]),512):
        sl = slice(i,i+512)
        x = train["x"][sl][train["y"][sl]>=0].astype(np.float64)
        count += np.isfinite(x).sum(0)
        x[~np.isfinite(x)] = 0
        sums += x.sum(0)
        squares += (x*x).sum(0)
    mean = sums/count.clip(min=1)
    return np.stack([mean,np.maximum(squares/count.clip(min=1)-mean**2,1e-6)**.5]).astype("float32")


def tensors(data, device):
    return {k:torch.as_tensor(data[k],device=device) for k in ("x","hist","sim","y","seen","total","last")}


class ContextRanker(nn.Module):
    def __init__(self, mode, norm, dim=64):
        super().__init__()
        self.mode = mode
        self.register_buffer("norm", torch.as_tensor(norm))
        self.project = nn.Sequential(nn.Linear(norm.shape[1]*2,dim),nn.LayerNorm(dim),nn.GELU())
        def layer():
            return nn.TransformerEncoderLayer(dim,4,dim*2,.1,"gelu",batch_first=True,norm_first=True)
        if mode in ("list","joint","experts"):
            self.layers = nn.ModuleList([layer(),layer()])
        if mode in ("cross","joint","experts"):
            self.event = nn.Linear(7,dim)
            self.cross = nn.MultiheadAttention(dim,4,dropout=.1,batch_first=True)
            self.bias = nn.Parameter(torch.tensor([[1.,1.],[2.,2.],[0.,3.],[0.,0.]]))
            self.empty = nn.Parameter(torch.zeros(1,1,dim))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,32),nn.GELU(),
                                  nn.Linear(32,2 if mode=="experts" else 1))
        if mode=="experts":
            self.gate = nn.Linear(dim,1)

    def forward(self, x, hist, sim, valid, seen):
        z = (x.float()-self.norm[0])/self.norm[1]
        z = torch.cat([z.nan_to_num().clamp(-6,6), (~z.isfinite()).float()], -1)
        c = self.project(z)
        pad = ~valid
        if self.mode != "list":
            # Токен пустой истории нужен, чтобы все ключи никогда не были замаскированы.
            h = self.event(hist.float())
            h = torch.cat([h,self.empty.expand(len(c),1,-1).to(h.dtype)],1)
            hp = F.pad(hist[:,:,:3].sum(-1)==0,(0,1),value=False)
            rel = torch.stack([sim.float().clamp(-125,125)/125, (sim==127).float()],-1)
            bias = F.linear(rel,self.bias).permute(0,3,1,2)
            mask = F.pad(bias,(0,1)).masked_fill(hp[:,None,None,:],float("-inf"))
            c = c+self.cross(c,h,h,attn_mask=mask.flatten(0,1).to(c.dtype),need_weights=False)[0]
            if self.mode in ("joint","experts"):
                c = torch.cat([c,h],1)
                pad = torch.cat([pad,hp],1)
        for layer in getattr(self,"layers",[]):
            c = layer(c,src_key_padding_mask=pad)
        c = c[:,:valid.shape[1]]
        logits = self.head(c).float()
        if self.mode != "experts":
            return logits.squeeze(-1)
        # Отдельные распределения внутри просмотренных и новых, плюс выбор режима.
        pooled = (c*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        gate = self.gate(pooled).float()
        def expert(mask, channel):
            return F.log_softmax(logits[:,:,channel].masked_fill(~(valid & mask),-1e4),1)
        return torch.where(seen,expert(seen,0)+F.logsigmoid(gate),
                           expert(~seen,1)+F.logsigmoid(-gate))


def objective(score,y,total,kind):
    pos = y==1
    score = score.float().masked_fill(y<0,-1e4)
    if kind=="softmax":
        return -(F.log_softmax(score,1)*pos).sum(1)/pos.sum(1).clamp_min(1)
    if kind=="listmle":
        # Случайный порядок равных позитивов. Порядок нулей в лосс не входит.
        order = (pos.float()+torch.rand_like(score)).argsort(1,descending=True)
        s = score.gather(1,order)
        denominator = torch.logcumsumexp(s.flip(1),1).flip(1)
        return ((denominator-s)*pos.gather(1,order)).sum(1)/pos.sum(1).clamp_min(1)
    if kind!="lambda":
        raise ValueError(kind)
    # LambdaLoss. Вес пары равен изменению NDCG@10 при обмене двух позиций.
    ranks = score.detach().argsort(1,descending=True).argsort(1)
    discount = (1/torch.log2(ranks+2.)).masked_fill(ranks>=10,0)
    idcg = (1/torch.log2(torch.arange(2,12,device=y.device).float())).cumsum(0)[total.long().clamp(1,10)-1]
    weight = (discount[:,:,None]-discount[:,None,:]).abs()/idcg[:,None,None]
    weight *= pos[:,:,None] & (y[:,None,:]==0)
    return (weight*F.softplus(score[:,None,:]-score[:,:,None])).sum((1,2))/score.shape[1]


def forward(net, batch):
    return net(batch["x"],batch["hist"],batch["sim"],batch["y"]>=0,batch["seen"])


@torch.no_grad()
def predict(net, data, batch):
    net.eval()
    return torch.cat([forward(net,{k:v[i:i+batch] for k,v in data.items()}).cpu()
                      for i in range(0,len(data["x"]),batch)]).numpy()


def fit(mode,loss,norm,train,valid,raw,out,batch,epochs,seed):
    name = f"{mode}_{loss}"
    path = out/(name+".pt")
    device = train["x"].device
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = ContextRanker(mode,norm).to(device)
    if not path.exists():
        optim = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        amp = device.type=="cuda"
        scaler = torch.amp.GradScaler("cuda",enabled=amp)
        best, stale = -1., 0
        for ep in range(1,epochs+1):
            t = time.monotonic()
            net.train()
            for ids in torch.randperm(len(train["x"]),device=device).split(batch):
                b = {k:v[ids] for k,v in train.items()}
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device.type,enabled=amp):
                    score = forward(net,b)
                values = objective(score,b["y"],b["total"],loss)
                w = torch.where(b["last"],1.,.25)
                value = (values*w).sum()/w.sum()
                scaler.scale(value).backward()
                scaler.unscale_(optim)
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                scaler.step(optim)
                scaler.update()
            scores = predict(net,valid,batch)
            metric = ndcg(scores,raw)[raw["tune"]].mean()
            print(f"{name} | эпоха {ep} | {time.monotonic()-t:.1f} с | tune {metric:.6f}",flush=True)
            if not np.isfinite(metric):
                raise ValueError("Нет запросов tune или некорректная метрика")
            if metric>best:
                best,stale = metric,0
                torch.save(dict(state=net.state_dict(),mode=mode,epoch=ep,loss=loss),path.with_suffix(".tmp"))
            else:
                stale += 1
                optim.param_groups[0]["lr"] *= .5
                if stale>=2:
                    break
        path.with_suffix(".tmp").replace(path)
    else:
        print("Готовые веса",name,flush=True)
    obj = torch.load(path,map_location=device,weights_only=True)
    net.load_state_dict(obj["state"])
    return predict(net,valid,batch), obj["epoch"]


def interval(delta, users):
    # Парный бутстрэп по покупателям сохраняет все запросы выбранного покупателя.
    _, idx = np.unique(users,return_inverse=True)
    sums = np.bincount(idx,weights=delta)
    counts = np.bincount(idx)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(1000):
        sample = rng.integers(len(sums),size=len(sums))
        values.append(sums[sample].sum()/counts[sample].sum())
    return np.quantile(values,[.025,.975]).tolist()


def report(raw, predictions, out):
    tune = raw["tune"]
    valid = raw["y"]>=0
    controls = {k:raw[k] for k in ("yeti65","yeti31")}
    trials = {k:(k,None,0.,s) for k,s in controls.items()}
    for name,(s,epoch) in predictions.items():
        z = standardize(s,valid)
        trials[name] = (None,name,1.,z)
        for base,b in controls.items():
            for w in (.1,.25,.5):
                trials[f"{base}+{name}@{w}"] = (base,name,w,(1-w)*standardize(b,valid)+w*z)
    # Выбор фиксируется только по tune, включая возможность сохранить исходную модель.
    means = {k:float(ndcg(v[-1][tune],{"y":raw["y"][tune],"total":raw["total"][tune]}).mean())
             for k,v in trials.items()}
    best = max(means,key=means.get)
    base,net,w,score = trials[best]
    result = dict(selected=best,base=base,network=net,weight=w)
    rows = []
    for name in sorted(trials,key=means.get,reverse=True):
        _,model,_,s = trials[name]
        m = ndcg(s,raw)
        rows.append(dict(model=name,epoch=predictions[model][1] if model else "",
                         tune=means[name],check=m[~tune].mean(),full=m.mean()))
    with (out/"comparison.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for k,b in controls.items():
        d = (ndcg(score,raw)-ndcg(b,raw))[~tune]
        result[k] = dict(delta=float(d.mean()),ci95=interval(d,raw["user"][~tune]))
    (out/"selection.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/"scores.npz",request=raw["request"],item=raw["item"],valid=valid,
                        **{k:s for k,(s,_) in predictions.items()})
    print("Выбор по tune",best,flush=True)
    for row in rows:
        if row["model"] in controls or row["model"]==best:
            print(row["model"],"check %.6f | весь срез %.6f"%(row["check"],row["full"]))
    print("Разница с Yeti31 на check",result["yeti31"])


def run(root, out, batch=128, epochs=6, smoke=False, cpu=False):
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    if smoke:
        batch,epochs = 32,1
    out.mkdir(exist_ok=True,parents=True)
    # Завершённые модели переиспользуются только при совпадении кода, данных и настроек.
    signature = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     data=(root/"version.txt").read_text(),batch=batch,epochs=epochs,smoke=smoke)
    config = out/"run.json"
    if config.exists() and json.loads(config.read_text()) != signature:
        raise ValueError("Настройки изменились. Укажи новую папку --out.")
    config.write_text(json.dumps(signature))
    limit = 256 if smoke else None
    raw = load_day(root,27,limit)
    if not smoke:
        if len(raw["y"])!=9706 or not raw["last"].all():
            raise ValueError("Неверный срез проверки")
        for key,expected in [("yeti65",.15951860454),("yeti31",.16011659579)]:
            np.testing.assert_allclose(ndcg(raw[key],raw).mean(),expected,atol=1e-8)
    if np.intersect1d(raw["user"][raw["tune"]],raw["user"][~raw["tune"]]).size:
        raise ValueError("Покупатель одновременно в tune и check")
    a,b = [load_day(root,d,limit) for d in (25,26)]
    train = {k:np.concatenate([a[k],b[k]]) for k in a}
    del a,b
    norm = stats(train)
    train = tensors(train,device)
    val = tensors(raw,device)
    print(device,"обучение",len(train["x"]),"валидация",len(raw["x"]),flush=True)
    predictions = {}
    for mode,loss in [("list","softmax"),("cross","softmax"),("joint","softmax"),
                      ("joint","listmle"),("joint","lambda"),("experts","softmax")]:
        predictions[mode+"_"+loss] = fit(mode,loss,norm,train,val,raw,out,batch,epochs,42)
    report(raw,predictions,out)
    (out/"features.json").write_bytes((root/"features.json").read_bytes())
    archive = out.parent/(out.name+".zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path.suffix in {".json",".csv",".npz",".pt"}:
                z.write(path,path.name)
        z.write(__file__,"stage33.py")
    print("Готово",archive)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--cpu",action="store_true")
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
