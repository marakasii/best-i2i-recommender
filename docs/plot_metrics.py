"""Графики локальной валидации. Для сборки достаточно соседнего metrics.csv."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
INK, MUTED, TEAL, BLUE, GRID = "#122c42", "#496075", "#007667", "#355fa7", "#dce6ee"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK})
df = pd.read_csv(HERE/"metrics.csv",index_col="id")


def plot(ids, name, title, pool=False):
    data = df.loc[ids]
    fig,ax = plt.subplots(figsize=(11,1.65+.43*len(ids)),dpi=150)
    fig.subplots_adjust(left=.307,right=.905,top=1-1.07/fig.get_figheight(),bottom=.32/fig.get_figheight())
    fig.text(.028,1-.34/fig.get_figheight(),title,fontsize=16,weight="bold")
    y = 1-.70/fig.get_figheight()
    if pool:
        fig.text(.028,y,"●  Recall@100",color=TEAL,weight="bold")
        fig.text(.22,y,"●  Recall всего пула",color=BLUE,weight="bold")
        ax.set_xlim(.31,.508)
    else:
        fig.text(.028,y,"NDCG@10   /   49 533 запроса   /   день 27",color=MUTED)
        ax.set_xlim(0,.18)
    ax.set_ylim(len(ids)-.45,-.55)
    ax.axis("off")
    for j,(key,row) in enumerate(data.iterrows()):
        ax.text(-.032,j,row.label,transform=ax.get_yaxis_transform(),ha="right",va="center",
                weight="bold" if key=="ensemble" else "normal")
        if pool:
            a,b = row.recall100,row.pool_recall
            ax.plot([a,b],[j,j],color=GRID,lw=5)
            for x,side,color in [(a,-1,TEAL),(b,1,BLUE)]:
                ax.scatter(x,j,color=color,s=76,zorder=3)
                ax.text(x+.005*side,j,f"{x:.4f}".replace(".",","),ha="right" if side<0 else "left",
                        va="center",color=color,weight="bold")
        else:
            c = TEAL if key=="ensemble" else BLUE
            ax.barh(j,row.ndcg10,color=c,height=.53)
            ax.text(row.ndcg10+.003,j,f"{row.ndcg10:.6f}".replace(".",","),va="center",color=c,weight="bold")
    fig.savefig(HERE/"images"/(name+".png"),facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    (HERE/"images").mkdir(exist_ok=True)
    plot(["pop","i2v","history","fill","covis","ranks","base","E","Pair","eight","scores","nine","relative","ensemble","extra75","yeti65"],
         "ndcg","Качество первой десятки на одном срезе")
    plot(["E","ensemble","extra75","yeti65","eight","scores","nine"],"recall","Сколько целей остаётся после отбора сотни",True)
