import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
B,O,A="#257de0","#f47230","#00b894"; INK,SEC,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,"axes.labelcolor":SEC,"xtick.color":SEC,"ytick.color":SEC})
OUT=__file__.rsplit("/",1)[0]+"/"
def style(ax):
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb"); ax.yaxis.grid(True,color=GRID,lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
def bars(ax,groups,series,ymax,labels="all",fs=9):
    style(ax); n=len(series); w=0.88/n; ax.set_xlim(-0.55,len(groups)-0.45); ax.set_ylim(0,ymax)
    for i,(name,col,v) in enumerate(series):
        for g,y in enumerate(v):
            if y is None: continue
            x=g-0.44+i*w; ax.add_patch(Rectangle((x+0.012,0),w-0.024,y,color=col,lw=0))
            if labels=="all" or g in labels: ax.text(x+w/2,y+ymax*0.012,f"{int(y+0.5):,}",ha="center",va="bottom",fontsize=fs,color=INK)
    ax.set_xticks(range(len(groups)),groups); ax.yaxis.set_major_formatter(lambda v,_:f"{v:,.0f}")
def head(f,t,s): f.text(0.04,0.955,t,fontsize=15,fontweight="bold",va="top"); f.text(0.04,0.89,s,fontsize=10.5,color=SEC,va="top")
def legend(f,series): f.legend(handles=[Rectangle((0,0),1,1,color=c) for _,c,_ in series],labels=[n for n,_,_ in series],loc="upper left",bbox_to_anchor=(0.033,0.845),ncol=len(series),frameon=False,fontsize=10.5,handlelength=1,handleheight=1)
CARD="NVFP4, one RTX 5060 Ti 16 GB at 150 W, greedy. "
# 1 parallel chats
ch=["1 chat","4","8","16","32","48","64"]
D={2:[("Basalt",B,[95.5,366.5,691.4,1212.0,1860.2,2021.4,2085.4]),("Basalt, --gdp-state bf16",A,[96.1,372.5,710.3,1285.0,2050.7,2254.5,2352.3]),("vLLM",O,[87.0,334.6,661.6,1214.1,2132.9,2513.4,2635.7])],
   4:[("Basalt",B,[59.6,229.0,430.8,753.7,1149.3,1249.8,1291.2]),("Basalt, --gdp-state bf16",A,[59.9,231.9,442.5,799.3,1270.3,1400.3,1457.2]),("vLLM",O,[53.9,207.9,410.2,753.5,1319.5,1555.5,1633.4])]}
f,ax=plt.subplots(1,2,figsize=(13,5.6),dpi=150)
for a,l in zip(ax,(2,4)): bars(a,ch,D[l],2900,fs=6); a.set_title(f"{l} loops",loc="left",fontsize=12,color=INK)
ax[0].set_ylabel("tokens per second, all chats"); f.subplots_adjust(left=0.065,right=0.985,top=0.72,bottom=0.075,wspace=0.12)
head(f,"Dory 2.0 4B: writing speed with 1 to 64 chats",CARD+"100-token prompts, 256 tokens a chat, best of 2 runs, no drafts. vLLM at 1 to 8 chats is from an earlier session."); legend(f,D[2]); f.savefig(OUT+"dory2-chats.png"); plt.close(f)
# 2 long prompts
P=[8,32,64,128,200]; f,ax=plt.subplots(1,2,figsize=(13,5.6),dpi=150)
L=[("Basalt",B,[2.62,11.52,26.02,64.19,121.59],[89.5,75.0,62.0,45.9,35.6]),("Basalt, --gdp-state bf16",A,[2.64,11.61,26.19,64.46,122.32],[89.8,75.3,62.2,46.1,35.7]),("vLLM",O,[2.23,9.92,22.52,55.80,106.20],[82.0,66.5,57.2,43.5,34.9])]
for k,(a,t,m) in enumerate(zip(ax,("Seconds to the first token (lower is better)","Writing speed after it, tokens per second"),(140,100))):
    style(a); a.set_ylim(0,m); a.set_xlim(0,212); a.set_xticks(P,[f"{p}k" for p in P]); a.set_xlabel("prompt tokens"); a.set_title(t,loc="left",fontsize=12,color=INK)
    for n,c,*v in L:
        y=v[k]; bf=c==A; a.plot(P,y,color=c,lw=2,ls=(0,(3,3)) if bf else "-",marker="o",ms=5 if bf else 9,mec="white",mew=0 if bf else 1.5,zorder=4 if bf else 3)
        if bf: continue
        up=(n=="Basalt"); a.annotate(f"{y[-1]:.0f}",(P[-1],y[-1]),xytext=(0,9 if up else -17),textcoords="offset points",ha="center",fontsize=10)
        a.annotate(f"{y[0]:.0f}" if k else f"{y[0]:.1f}",(P[0],y[0]),xytext=(0,9 if up else -17) if k else ((0,10) if up else (12,-4)),textcoords="offset points",ha="center" if k or up else "left",fontsize=10)
f.subplots_adjust(left=0.045,right=0.985,top=0.72,bottom=0.115,wspace=0.1); head(f,"Dory 2.0 4B: one chat with a long prompt, 2 loops",CARD+"The two Basalt lines nearly coincide. vLLM was measured in an earlier session."); legend(f,[(n,c,0) for n,c,*_ in L]); f.savefig(OUT+"dory2-long-prompts.png"); plt.close(f)
# 3 drafts
f,ax=plt.subplots(1,2,figsize=(13,5.6),dpi=150); g=["35-token prompt","1,691","8,994"]
light=lambda c:{B:"#84b9f3",O:"#f7a578",A:"#7fd9c6"}[c]
S={2:[("Basalt",light(B),[95.5,93.7,88.8]),("Basalt, --loop-draft 7",B,[110.7,107.1,101.2]),("bf16 state",light(A),[96.1,94.2,89.1]),("bf16 state, --loop-draft 7",A,[111.7,107.7,103.6]),("vLLM",light(O),[85,83,80]),("vLLM, 3 drafts",O,[98,91,87])],
   4:[("Basalt",light(B),[59.6,58.4,55.2]),("Basalt, --loop-draft 7",B,[91.9,82.5,81.8]),("bf16 state",light(A),[60.0,58.7,55.4]),("bf16 state, --loop-draft 7",A,[90.3,83.3,82.2]),("vLLM",light(O),[53,48,50]),("vLLM, 3 drafts",O,[83,71,66])]}
for a,l in zip(ax,(2,4)): bars(a,g,S[l],125); a.set_title(f"{l} loops",loc="left",fontsize=12,color=INK)
ax[0].set_ylabel("tokens per second"); f.subplots_adjust(left=0.055,right=0.985,top=0.72,bottom=0.075,wspace=0.1)
head(f,"Dory 2.0 4B: one chat, with and without drafts from the 1-loop pass",CARD+"256 tokens, median of 3 runs. vLLM was measured in an earlier session."); legend(f,S[2]); f.savefig(OUT+"dory2-drafts.png")
