"""34.1–34.6. Повторные обучения и поправка к готовому ранжированию."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch import nn

if __package__:
    from . import stage33 as s
else:
    import stage33 as s

PREVIOUS = ("list_softmax","cross_softmax","joint_softmax","joint_listmle","joint_lambda","experts_softmax")
NEW = ("dcn","residual","small_list","small_joint")
SEEDS = (42,43,44,45,46)


class DCNv2(nn.Module):
    """Параллельные ветки явных попарных взаимодействий и обычного MLP."""
    def __init__(self,norm):
        super().__init__()
        self.register_buffer("norm",torch.as_tensor(norm))
        dim = norm.shape[1]*2
        self.cross = nn.ModuleList([nn.Linear(dim,dim) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),
                                  nn.Dropout(.15),nn.Linear(128,64),nn.GELU())
        self.out = nn.Sequential(nn.LayerNorm(dim+64),nn.Linear(dim+64,1))

    def forward(self,x,hist,sim,valid,seen):
        z = (x.float()-self.norm[0])/self.norm[1]
        x0 = torch.cat([z.nan_to_num().clamp(-6,6),(~z.isfinite()).float()],-1)
        h = x0
        for layer in self.cross:
            h = h+x0*layer(h)
        return self.out(torch.cat([h,self.deep(x0)],-1)).squeeze(-1).float()


def network(name,norm):
    if name=="dcn":
        return DCNv2(norm)
    if name=="residual":
        model = s.ContextRanker("list",norm)
        # Стартовая поправка нулевая. Порядок до обучения совпадает с базовым.
        nn.init.zeros_(model.head[-1].weight)
        nn.init.zeros_(model.head[-1].bias)
        return model
    if name.startswith("small_"):
        model = s.ContextRanker(name[6:],norm,dim=32)
        model.layers = model.layers[:1]
        return model
    return s.ContextRanker(name.split("_")[0],norm)


def train_new(name,seed,norm,train,valid,raw,path,batch,epochs):
    device = train["x"].device
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = network(name,norm).to(device)
    if not path.exists():
        optimizer = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        amp = device.type=="cuda"
        scaler = torch.amp.GradScaler("cuda",enabled=amp)
        best, stale = -1.,0
        for epoch in range(1,epochs+1):
            t = time.monotonic()
            net.train()
            for ids in torch.randperm(len(train["x"]),device=device).split(batch):
                b = {k:v[ids] for k,v in train.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type,enabled=amp):
                    scores = s.forward(net,b)
                if name=="residual":
                    scores = scores.float()+b["teacher"]
                losses = s.objective(scores,b["y"],b["total"],"softmax")
                weight = torch.where(b["last"],1.,.25)
                loss = (weight*losses).sum()/weight.sum()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                scaler.step(optimizer)
                scaler.update()
            pred = s.predict(net,valid,batch)
            if name=="residual":
                pred = pred+raw["yeti31"]
            metric = s.ndcg(pred,raw)[raw["tune"]].mean()
            print(f"{name} | эпоха {epoch} | {time.monotonic()-t:.1f} с | tune {metric:.6f}",flush=True)
            if not np.isfinite(metric):
                raise ValueError("Некорректная метрика")
            if metric>best:
                best,stale = metric,0
                torch.save(dict(state=net.state_dict(),mode=name,epoch=epoch),path.with_suffix(".tmp"))
            else:
                stale += 1
                optimizer.param_groups[0]["lr"] *= .5
                if stale>=2:
                    break
        path.with_suffix(".tmp").replace(path)
    obj = torch.load(path,weights_only=True,map_location=device)
    net.load_state_dict(obj["state"])
    return s.predict(net,valid,batch),obj["epoch"]


def table(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(raw,means,out):
    # Проверяем средние по seed. Выбирать единичный удачный seed запрещает сам состав trials.
    mask = raw["y"]>=0
    tune = raw["tune"]
    controls = {k:raw[k] for k in ("yeti31","yeti65")}
    rows = []
    best = None

    def trial(name,score,base=None,parts=None,weight=0.):
        nonlocal best
        m = s.ndcg(score,raw)
        t = float(m[tune].mean())
        rows.append(dict(model=name,tune=t,check=m[~tune].mean(),full=m.mean()))
        if best is None or t>best[0]:
            best = (t,dict(selected=name,base=base,models=parts or [],weight=weight),m)

    for name,b in controls.items():
        trial(name,b,name)
    z = {name:s.standardize(score,mask) for name,score in means.items() if name!="residual"}
    # Фиксированные комбинации ограничивают число вариантов на многократно изученном tune.
    groups = [[n] for n in z]+[["list_softmax","cross_softmax","dcn"],
                                ["small_list","small_joint"],list(z)]
    for group in groups:
        label = "+".join(group) if len(group)<=3 else "all_non_residual"
        score = s.standardize(np.mean([z[n] for n in group],axis=0),mask)
        trial(label,score,parts=group,weight=1.)
        for base,b in controls.items():
            b = s.standardize(b,mask)
            for w in (.1,.25,.5):
                trial(f"{base}+{label}@{w}",(1-w)*b+w*score,base,group,w)
    # Поправка обучалась как слагаемое, сохраняем её исходный масштаб.
    for base,b in controls.items():
        for w in (.25,.5,1.):
            trial(f"{base}+residual@{w}",b+w*means["residual"],base,["residual"],w)
    rows.sort(key=lambda r:r["tune"],reverse=True)
    table(out/"comparison.csv",rows)
    _,choice,metric = best
    for name,b in controls.items():
        delta = (metric-s.ndcg(b,raw))[~tune]
        choice[name] = dict(delta=float(delta.mean()),ci95=s.interval(delta,raw["user"][~tune]))
    (out/"selection.json").write_text(json.dumps(choice,indent=2))
    print("Выбор по tune",choice,flush=True)
    np.savez_compressed(out/"scores.npz",request=raw["request"],item=raw["item"],valid=mask,**means)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root,out,batch=128,smoke=False,cpu=False):
    device = torch.device("cuda" if not cpu and torch.cuda.is_available() else "cpu")
    limit,epochs,seeds = (256,1,SEEDS[:2]) if smoke else (None,6,SEEDS)
    data = root/"data"
    old = root/"previous"
    meta = json.loads((old/"run.json").read_text())
    if meta["code"]!=sha(Path(s.__file__)) or meta["data"]!=(data/"version.txt").read_text() or meta["smoke"]:
        raise ValueError("Архивы этапов 33 и 34 отличаются по версии")
    out.mkdir(exist_ok=True,parents=True)
    cfg = dict(code=sha(Path(__file__)),stage33=meta,seeds=list(seeds),batch=batch,
               epochs=epochs,smoke=smoke,teachers=[sha(root/f"teacher{d}.npz") for d in (25,26)])
    config = out/"run.json"
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError("Изменились условия. Выбери новую папку результатов")
    config.write_text(json.dumps(cfg))
    raw = s.load_day(data,27,limit)
    if np.intersect1d(raw["user"][raw["tune"]],raw["user"][~raw["tune"]]).size:
        raise ValueError("Пересечение покупателей")
    if not smoke:
        for name,ref in [("yeti65",.15951860454),("yeti31",.16011659579)]:
            np.testing.assert_allclose(s.ndcg(raw[name],raw).mean(),ref,atol=1e-8)
    with np.load(old/"scores.npz") as prev:
        for name in ("request","item"):
            np.testing.assert_array_equal(raw[name],prev[name][:limit])
        np.testing.assert_array_equal(raw["y"]>=0,prev["valid"][:limit])
        previous = {k:prev[k][:limit] for k in PREVIOUS}
    days = []
    for day in (25,26):
        part = s.load_day(data,day,limit)
        with np.load(root/f"teacher{day}.npz") as teacher:
            np.testing.assert_array_equal(part["request"],teacher["request"][:limit])
            part["teacher"] = teacher["score"][:limit]
        days.append(part)
    train = {k:np.concatenate([p[k] for p in days]) for k in days[0]}
    del days,part
    norm = s.stats(train)
    teacher = torch.as_tensor(train["teacher"],device=device)
    train = s.tensors(train,device)
    train["teacher"] = teacher
    valid = s.tensors(raw,device)
    print(device,"обучение",len(train["x"]),"валидация",len(raw["y"]),flush=True)
    stats,means = [],{}
    for name in PREVIOUS+NEW:
        scores = []
        for seed in seeds:
            path = out/str(seed)/(name+".pt")
            path.parent.mkdir(exist_ok=True)
            if seed==42 and name in PREVIOUS:
                pred = previous[name]
                path.write_bytes((old/path.name).read_bytes())
                epoch = torch.load(path,weights_only=True,map_location="cpu")["epoch"]
                print(name,"seed 42 из этапа 33",flush=True)
            else:
                print(name,"seed",seed,flush=True)
                if name in PREVIOUS:
                    mode,loss = name.split("_")
                    pred,epoch = s.fit(mode,loss,norm,train,valid,raw,path.parent,batch,epochs,seed)
                else:
                    pred,epoch = train_new(name,seed,norm,train,valid,raw,path,batch,epochs)
            scores.append(pred)
            score = pred+raw["yeti31"] if name=="residual" else pred
            m = s.ndcg(score,raw)
            stats.append(dict(model=name,seed=seed,epoch=epoch,tune=m[raw["tune"]].mean(),
                              check=m[~raw["tune"]].mean(),full=m.mean()))
        means[name] = np.mean(scores,axis=0)
        table(out/"seeds.csv",stats)
    evaluate(raw,means,out)
    (out/"features.json").write_bytes((data/"features.json").read_bytes())
    dest = out.parent/(out.name+".zip")
    with ZipFile(dest.with_suffix(".partial"),"w",ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.suffix in {".json",".csv",".npz",".pt"}:
                z.write(p,p.relative_to(out))
        z.write(__file__,"stage34.py")
        z.write(s.__file__,"stage33.py")
    dest.with_suffix(".partial").replace(dest)
    print("Готово",dest,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--cpu",action="store_true")
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
