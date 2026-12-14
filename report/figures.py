"""Redraw each plate at its final print width. Run from any directory."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from report_art import (Drawing, style, SEA, GREEN, CLAY, BROWN, BLUE, NAVY,
                        GREY, INK, SUBTLE, PAPER, WARM, guides, series, legend)

HERE=Path(__file__).resolve().parent
OUT=HERE/'figures'
OUT.mkdir(exist_ok=True)
def read(stem):
    return json.loads((HERE.parent/'results'/(stem+'.json')).read_text(encoding='utf8'))

stats=read('corpus')
attn=read('attention')
study=read('studies')
f3,f4,e6=[study[s] for s in ('foundation','draft','topic')]
style()
plt.rcParams['svg.hashsalt']='group12'
light='#e4f5f3'
peach='#f8e5d9'
ice='#e2eaef'

def save(d,name):
    d.fig.savefig(OUT/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
    svg = OUT/(name+'.svg')
    d.fig.savefig(svg, metadata={'Date':None})
    lines = svg.read_text(encoding='utf8').splitlines()
    svg.write_text('\n'.join(line.rstrip() for line in lines)+'\n', encoding='utf8', newline='\n')
    plt.close(d.fig)

def panel(d,x,y,label,title):
    d.panel(x,y,label)
    d.text(x+6.7,y,title,11.3,ha='left',weight='semibold')

def tile(d,x,y,w,h,text,fc='white',ec=INK,fs=10.2):
    d.box(x-w/2,y-h/2,w,h,fc,ec,.74,1.6)
    d.text(x,y,text,fs)

def node(d,x,y,t,fc='white',ec=INK,r=3.4):
    d.dot(x,y,r,fc,ec,.76)
    d.text(x,y,str(t),10.1)

def edge(d,p,q,color=GREY,lw=.76,gap=3.6):
    p,q=np.array(p),np.array(q)
    u=(q-p)/np.linalg.norm(q-p)
    d.arrow(p+gap*u,q-gap*u,color=color,lw=lw,length=1.9,width=1.28)

def mini(d,x,y,w=10,h=13):
    d.box(x,y,w,h,'white',GREY,.65,z=4)
    for i in range(5):
        d.line((x+1.4,y+2+i*(h-4)/4),(x+w*(.6 if i==4 else .86),y+2+i*(h-4)/4),color=GREEN if i==0 else GREY,lw=1 if i==0 else .48,z=4)

def intro():
    d=Drawing(76)
    panel(d,1,3,'a','References within the reading list')
    panel(d,87,3,'b','Papers citing the Transformer')
    a=np.zeros((15,15),int)
    for s,t in attn['edges_by_rank']:a[s-1,t-1]=1
    x,y,u=18.5,14,3.52
    colors=[[CLAY if v and j==10 else SEA if v else ice if i==j else 'white'
             for j,v in enumerate(row)] for i,row in enumerate(a)]
    d.matrix(x,y,15,15,u,colors=colors,grid='#97a4a9',linewidth=.38)
    for i in range(15):
        c=BROWN if i==10 else GREY
        d.text(x+(i+.5)*u,y-2.6,str(i+1),8.3,c)
        d.text(x-1.5,y+(i+.5)*u,str(i+1),8.7,c,'right')
    d.box(x+u*10,y,u,u*15,'none',BROWN,.86,z=6)
    d.text(x+7.5*u,7.3,'Cited paper rank',9.7)
    d.text(8,40,'Citing paper rank',10,rotation=90)
    d.line((x+10.5*u,y+15*u),(x+10.5*u,70),(41,70),color=BROWN)
    d.text(40,70,'Rank 11',10,BROWN,'right')
    ax=d.axes(98,13,64,44)
    years=list(map(int,attn['cited_by_year']))
    vals=list(attn['cited_by_year'].values())
    ax.bar(years,vals,color=[SEA]*9+[BLUE],edgecolor=[GREEN]*9+[NAVY],lw=.8,width=.78)
    ax.set_xticks([2017,2019,2021,2023,2025])
    ax.set_yticks([0,1000,2000,3000],['0','1,000','2,000','3,000'])
    ax.set_ylim(0,3100)
    ax.spines[['top','right']].set_visible(False)
    ax.text(2016.65,2550,'13,849 in total',fontsize=10.3)
    ax.text(2016.65,2170,'2017–26',fontsize=9.5,color=SUBTLE)
    d.text(130,67,'Publication year of citing paper',10.1)
    d.text(130,72,'Last bar covers part of 2026',9.7,NAVY)
    save(d,'attention')

def corpus():
    d=Drawing(81)
    panel(d,1,3,'a','Growth of the core collection')
    panel(d,83,3,'b','Where references point')
    ax=d.axes(13.6,14,61,47)
    years=list(map(int,stats['by_year']))
    values=np.array(list(stats['by_year'].values()))/1000
    ax.bar(years,values,color=[SEA]*16+[BLUE],edgecolor=[GREEN]*16+[NAVY],width=.81,lw=.65)
    ax.set_xticks([2010,2014,2018,2022,2026])
    ax.set_ylim(0,25)
    ax.set_yticks([0,5,10,15,20,25])
    ax.set_xlim(2009,2027)
    ax.spines[['top','right']].set_visible(False)
    ax.annotate('22,167 in 2025',xy=(2024.55,22),xytext=(2012.2,22),fontsize=10.2,
                arrowprops=dict(arrowstyle='->',color=GREY,lw=.85),va='center')
    d.text(3.5,38,'Papers (thousands)',10.2,rotation=90)
    d.text(44,72,'Publication year',10.4)
    d.text(44,77,'2026 is incomplete',9.8,NAVY)
    # Proportional alluvial diagram. The two outer branches sum to all links.
    n=stats['edges']
    parts=[stats['internal'],stats['outside_edges_with_metadata_row'],stats['singleton_outside']]
    h=43
    ys=20
    for i,(v,fc,ec,dy,title) in enumerate(zip(parts,[SEA,BLUE,CLAY],[GREEN,NAVY,BROWN],
                [12,40,70],['Core papers','Outside, ≥2 citations','Outside, one citation'])):
        a=h*v/n
        yt=dy if i<2 else dy-2.2
        s=np.linspace(0,1,60)
        xp=87+25*s
        yp=ys+(yt-ys)*(s*s*(3-2*s))
        d.base.fill_between(xp,yp,yp+a,facecolor=fc,edgecolor=ec,lw=.65)
        d.box(111,yt,2.5,a,fc,ec,.7)
        d.text(116,yt+a/2-2.2,title,9.9,INK,'left')
        d.text(116,yt+a/2+2.7,f'{v:,}  ({100*v/n:.1f}%)',9.7,ec,'left')
        ys+=a
    d.box(84.8,20,2.2,h,'white',GREY,.65)
    d.text(86,14,'5,519,091',9.6,GREY)
    save(d,'corpus')

def task_views():
    d=Drawing(71)
    titles=['Citations at a cutoff','A masked draft','A topic query']
    for i,t in enumerate(titles):
        x=1+i*56
        panel(d,x,3,'abc'[i],t)
        if i: d.line((x-3,1),(x-3,69),color=PAPER,lw=.65)
        pts={'A':(x+12,45),'B':(x+37,45),'C':(x+8,27),'D':(x+26,27),'Q':(x+44,27),'F':(x+26,12)}
        links=['CA','DA','DB','QB','QD','FC','FQ']
        for pair in links:
            s,t=pair
            if (i<2 and s=='F') or (i==1 and 'Q' in pair):
                d.line(pts[s],pts[t],color=BROWN if i==1 and 'Q' in pair else PAPER,ls='--',lw=.72,z=1)
            else:
                edge(d,pts[s],pts[t],GREEN if t=='A' else GREY)
        for k,p in pts.items():
            fc,ec=('white',PAPER) if (k=='F' and i<2) else (CLAY,BROWN) if (k=='Q' and i==1) else (SEA,GREEN) if k=='A' else (BLUE,NAVY) if k=='B' else ('white',GREY)
            node(d,*p,k,fc,ec)
        d.text(x+25,54,['Rank eligible nodes','Recover Q’s references','Rank the full collection'][i],10.2)
        if i==0:
            d.text(x+25,62,r'$d^-(A)=2,\quad d^-(B)=2$',11.8,GREEN)
        elif i==1:
            d.text(x+25,62,r'$Y_Q=\{B,D\}$',11.8,BROWN)
        else:
            d.text(x+25,62,r'$q\ \longrightarrow\ (p_1,\ldots,p_k)$',11.8,NAVY)
    save(d,'views')

def credit():
    d=Drawing(88)
    panel(d,1,3,'a','Citations')
    panel(d,55,3,'b','Flow of evidence')
    panel(d,113,3,'c','Credit received')
    pos=[(7,45),(22,20),(22,45),(44,32)]
    for j,(i,k) in enumerate([(1,0),(2,0),(3,1),(3,2)]):
        edge(d,pos[i],pos[k])
    for i,p in enumerate(pos):
        node(d,*p,'ABCD'[i], [SEA,BLUE,BLUE,CLAY][i],[GREEN,NAVY,NAVY,BROWN][i])
    for x,t in [(7,'2017'),(22,'2019'),(44,'2021')]:
        d.text(x,54,t,9.3,SUBTLE)
    pos=[(60,32),(82,18),(82,46),(103,32)]
    for (i,j),w,tx,ty in zip([(0,1),(0,2),(1,3),(2,3)],['1','1','0.6','0.4'],[69,69,95,95],[21,43,21,43]):
        edge(d,pos[i],pos[j],GREEN if i==0 else GREY,1 if w!='0.4' else .72)
        d.text(tx,ty,w,10.4)
    for i,p in enumerate(pos):node(d,*p,'ABCD'[i],[SEA,BLUE,BLUE,CLAY][i],[GREEN,NAVY,NAVY,BROWN][i])
    for x,y,l in [(82,10,'0.6'),(82,54,'0.4'),(60,41,'2.5'),(103,41,'0')]:
        d.text(x,y,l,10.5,GREEN if x==60 else NAVY)
    d.text(138,12,'Direct     Indirect',9.9)
    for i,(k,v,w) in enumerate([('A',2,.5),('B',.6,0),('C',.4,0),('D',0,0)]):
        y=20+i*9
        d.text(116,y,k,10.4)
        d.line((121,y),(154,y),color=PAPER,lw=.5,z=0)
        if v: d.box(121,y-2.45,13*v,4.9,SEA,GREEN)
        if w: d.box(121+13*v,y-2.45,13*w,4.9,CLAY,BROWN)
        d.text(157,y,f'{v+w:g}',10.3,INK,'left')
    d.line((121,16),(121,51),color=GREY)
    d.line((1,59),(165,59),color=PAPER)
    panel(d,1,65,'d','One edge')
    for j,(x,t,v) in enumerate([(43,'Cosine rank','1.00 ≥ 0.75'),(79,'Reference overlap','0.00 < 0.05'),(115,'Term overlap','0.16 ≥ 0.10')]):
        d.text(x,66,t,9.7)
        tile(d,x,76,29,9,v,light if j!=1 else 'white', GREEN if j!=1 else GREY)
    d.arrow((131,76),(137,76))
    tile(d,151,76,25,11,'2 votes\nStrong',SEA,GREEN,9.8)
    d.text(11,76,r'$D\to B$',11.4)
    d.arrow((20,76),(27,76))
    save(d,'credit')

def scoring():
    d=Drawing(95)
    panel(d,1,3,'a','Component ranks for one paper')
    panel(d,105,3,'b','Two weighted means')
    for row,(fc,ec,txt,vs,ws,kind) in enumerate([(SEA,GREEN,['Citations','PageRank','HITS','Core'],[.7,.9,.8,.35],[.20,.35,.35,.10],'Authority'),(BLUE,NAVY,['Breadth','Years','Reach','Credit'],[.5,.9,.7,.6],[.30,.30,.20,.20],'Foundation')]):
        y=18+row*32
        d.box(.8,y-9,99,29,fc,ec,.8,3.2)
        for j,(t,v,w) in enumerate(zip(txt,vs,ws)):
            x=14+24*j
            d.text(x,y-4.3,t,10.1)
            tile(d,x,y+3,17,7,f'{v:.2f}','white',ec)
            d.text(x,y+12,r'$\times$ '+f'{w:.2f}',9.9)
        d.arrow((100,y+4),(106,y+4))
        d.text(120,y-4,kind,10.5)
        tile(d,120,y+4,25,9,f'{np.dot(vs,ws):.3f}',fc,ec,11.2)
        d.arrow((132.5,y+4),(143,y+4),(143,34 if row==0 else 42))
    d.plus(143,38,2.9)
    d.text(153,28,'½ each',10.2,SUBTLE)
    d.arrow((146,38),(150,38))
    tile(d,158,38,15,10,'0.725',CLAY,BROWN,10.6)
    d.text(158,48,'Score',10.2)
    panel(d,1,77,'c','Choose the comparison group before computing ranks')
    for x,t,lab,col in [(28,'All eligible papers','Global',GREEN),(86,'Same year and topic','Cohort',NAVY),(142,'First five years','Window',BROWN)]:
        d.text(x,84,t,10.1)
        d.text(x,90,lab,10.4,col,weight='semibold')
    save(d,'scoring')


def retrieval():
    d=Drawing(99)
    panel(d,1,3,'a','Text retrieval')
    mini(d,2,23,12,17)
    d.text(8,46,'Draft',10.2)
    d.line((14,31),(20,31))
    d.dot(20,31,.6,INK)
    for i,(y,fc,ec,label,labels) in enumerate([(17,SEA,GREEN,'BM25+','ACBD'),(45,BLUE,NAVY,'SVD cosine','BCDA')]):
        d.arrow((20,31),(20,y),(26,y))
        d.box(26.5,y-10,50,20,fc,ec,.7,2.7)
        d.text(38.5,y,label,10.1)
        d.matrix(52,y-7,4,1,6,3.5,labels=list(labels),size=8.6,edge=ec,grid=ec)
        d.text(67.5,y,'Top\n300',9.6)
        d.arrow((76.5,y),(84,y),(84,28 if i==0 else 34))
    d.plus(84,31,2.5)
    d.text(94,23,'RRF',10.1)
    d.arrow((86.5,31),(100,31))
    d.matrix(101,17,4,2,12,7,labels=[['B','3, 1'],['C','2, 2'],['A','1, 4'],['D','4, 3']],size=9.7,
             colors=[['white',light],['white',light],['white',ice],['white',ice]],grid=GREY)
    d.text(113,12,'Two ranks',10)
    d.arrow((125,31),(134,31))
    tile(d,150,31,30,15,'100 text\ncandidates',light,GREEN)
    d.text(114,50,'Reciprocal ranks',9.8,SUBTLE)
    d.text(114,55,'use offset 60',9.8,SUBTLE)
    d.line((.6,60),(165,60),color=PAPER)
    panel(d,1,66,'b','Citation expansion')
    d.arrow((150,38.5),(150,62),(87,62),(87,68),(16,68),(16,74))
    d.arrow((150,62),(150,74))
    d.dot(150,62,.6,INK)
    tile(d,16,82,30,14,'First 15\nseeds',SEA,GREEN)
    d.arrow((31,82),(38,82))
    pts=[(43,74),(43,82),(43,90),(66,77),(66,88),(83,82)]
    for i,j in [(0,3),(1,3),(2,4),(3,5),(4,5)]:
        edge(d,pts[i],pts[j],GREY,.72,3.15)
    for p,lab in zip(pts,'BCAXYZ'):
        node(d,*p,lab,SEA if p[0]==43 else BLUE,GREEN if p[0]==43 else NAVY,2.96)
    d.arrow((87,82),(94,82))
    tile(d,110,82,31,14,'Up to 100\nnew papers',BLUE,NAVY)
    d.arrow((125.5,82),(134,82))
    tile(d,149.5,82,31,14,'Up to 200\ncandidates',peach,BROWN)
    d.text(63,96,'X has two direct votes. Z has paths through X and Y.',9.6,SUBTLE)
    save(d,'retrieval')

def blend():
    d=Drawing(92)
    panel(d,1,3,'a','Feature construction')
    for i,(x,lab,n,fc,ec) in enumerate([(15,'Text','7',light,GREEN),(48,'Graph','6',ice,NAVY),(81,'Age, venue','3',peach,BROWN),(120,'Derived','8','white',GREY)]):
        d.text(x,11,lab,10)
        n=int(n)
        d.matrix(x-1.64*n,16,3,n,3.28,4,colors=[[fc]*n for _ in range(3)],grid=ec,edge=ec,linewidth=.43)
        d.text(x,32,f'{n} inputs',9.6,ec)
    d.arrow((136,22),(142,22))
    tile(d,154,22,21,15,'3 pairs\n× 24',ice,NAVY)
    panel(d,1,42,'b','Reranking within one draft')
    for k,(y,fc,ec,title,raw,norm,wt) in enumerate([(57,SEA,GREEN,'LambdaMART',['2','4','1'],['0.33','1.00','0.00'],'0.25'),(79,BLUE,NAVY,'Log support',['0.9','0.1','0.5'],['1.00','0.00','0.50'],'0.75')]):
        d.box(1,y-9.5,98,19,fc,ec,.76,2.5)
        d.text(16,y,title,10.1)
        d.matrix(33,y-7,3,2,8,14/3,labels=list(zip('ABC',raw)),size=9.4,grid=ec)
        d.arrow((49,y),(59,y))
        d.matrix(60,y-7,3,1,12,14/3,labels=[[a] for a in norm],size=9.4,grid=ec)
        d.text(85,y,r'$\times$ '+wt,10.8)
        d.arrow((99,y),(106,y),(106,64.8 if k==0 else 71.2))
    d.plus(106,68,2.7)
    d.arrow((109,68),(115,68))
    d.text(126,52,'Hybrid',10.2)
    d.matrix(115,56,3,2,10.7,8,labels=[['A','.833'],['C','.375'],['B','.250']],colors=[[peach,peach],['white','white'],['white','white']],size=9.6,grid=GREY)
    d.arrow((136.5,68),(142,68))
    d.text(153,52,'Greedy step',10)
    for k,letter in enumerate('ACB'):
        node(d,153,60+8*k,letter,CLAY if k==0 else 'white',BROWN,3.2)
    d.text(138,85,'A selected first',9.9,SUBTLE)

    save(d,'blend')

def topic():
    d=Drawing(101)
    panel(d,1,3,'a','Search the core twice')
    d.text(10,32,'Topic',10.6)
    d.line((16,32),(20,32))
    d.dot(20,32,.6,INK)
    for j,(y,label,fc,ec) in enumerate([(18,'BM25',SEA,GREEN),(46,'MiniLM',BLUE,NAVY)]):
        d.arrow((20,32),(20,y),(26,y))
        d.box(26,y-10,62,20,fc,ec,.8,3)
        d.text(37,y,label,10.8)
        if j==0:
            for i,(t,w) in enumerate([('term 1',4),('term 2',9)]):
                d.text(53,y-3+6*i,t,9.3)
                d.box(60,y-5+6*i,w,3.8,'white',ec)
        else:
            vals=np.array([[.05,.25,.13,.38],[.23,.04,.29,.05],[.09,.4,.2,.11]])
            d.matrix(48,y-6,3,4,4,4,colors=WARM(vals),grid=ec,linewidth=.42)
            d.text(69,y,r'$\cos$',10.6)
        d.matrix(75,y-7,3,1,8,14/3,labels=[[v] for v in ('ABC' if not j else 'CAB')],size=9.4,grid=ec)
        d.arrow((88,y),(96,y),(96,29 if j==0 else 35))
    d.plus(96,32,2.5)
    d.text(105,24,'RRF',10)
    d.arrow((98.5,32),(112,32))
    d.matrix(112,19,5,1,10,5.2,labels=[['A'],['C'],['B'],['…'],['Z']],grid=GREY,
        colors=[[light],[light],[light],['white'],[ice]],size=9.7)
    d.text(117,13,'Fused',10.3)
    d.arrow((122,32),(132,32))
    tile(d,148,32,31,16,'Keep first\n750 papers',light,GREEN)
    d.arrow((148,40),(148,61),(44,61),(44,70))
    d.line((1,58),(165,58),color=PAPER,z=1)
    panel(d,1,65,'b','Rerank')
    for y,fc,ec,lab in [(75,SEA,GREEN,'Divide by maximum'),(92,BLUE,NAVY,'Log, then min–max')]:
        if y==92:
            d.text(14,y,'Core citations',9.8)
            d.arrow((27,y),(34,y))
        tile(d,58,y,48,10,lab,fc,ec)
        d.arrow((82,y),(89,y))
        d.text(95,y,r'$R_i$' if y==75 else r'$I_i$',12.3)
        d.arrow((101,y),(109,y),(109,80.5 if y==75 else 86.5))
    d.text(18,75,'Fused score',9.8)
    d.arrow((28,75),(34,75))
    d.plus(109,83.5,2.55)
    d.arrow((112,83.5),(121,83.5))
    d.matrix(121,72,3,1,10,7.5,labels=[['C'],['A'],['Z']],colors=[[peach],['white'],[peach]],size=10.2,grid=GREY)
    d.arrow((131,83.5),(138,83.5))
    for j in [2,1,0]:mini(d,142+j*3.8,76+j*1.4,12,15)
    d.text(151,98,'15 papers',10)
    save(d,'topic')

def matching():
    d=Drawing(71)
    for i,(a,t) in enumerate([('a','One paper'),('b','Two papers'),('c','A redundant hit')]):
        x=2+i*56
        panel(d,x,3,a,t)
        if i: d.line((x-3,0),(x-3,70),color=PAPER)
        d.text(x+9,12,'Hits',9.6,SUBTLE)
        d.text(x+36,12,'Paths',9.6,SUBTLE)
        pts=[(x+9,22),(x+9,34),(x+9,46),(x+36,22),(x+36,34),(x+36,46)]
        links=[(0,3),(0,4),(1,3),(2,3)]
        for j,(p,q) in enumerate(links):
            active=(i==0 and j==0) or (i>0 and j in (1,2))
            if p<=i: d.line(pts[p],pts[q],z=1,lw=1.75 if active else .76,color=GREEN if active else GREY,ls='-' if active else '--')
        for j in range(3):
            if j<=i:node(d,*pts[j],r'$p_'+str(j+1)+'$',SEA if j!=1 else BLUE,GREEN if j!=1 else NAVY,3.9)
            tile(d,*pts[3+j],9,8,'ABC'[j],peach if j!=2 else 'white',BROWN if j!=2 else GREY)
        d.text(x+22,57,'Matches = '+str(min(i+1,2)),10.5,GREEN,weight='semibold')
        d.text(x+22,64,'Breadth = 2/3',10.1)
    save(d,'matching')

def graph_results():
    d=Drawing(84)
    panel(d,1,3,'a','Association with publication year')
    panel(d,86,3,'b','Recovery of Test-of-Time papers')
    ax=d.axes(24,14,51,51)
    rho=f3['year_rho']
    for i,v in enumerate(rho.values()):
        ax.barh(i,v,color=SEA if v<0 else CLAY,edgecolor=GREEN if v<0 else BROWN,height=.55,lw=.7)
        ax.text(v-.016 if v<-.15 else v+.015,i,f'{v:+.3f}'.replace('-','−'),ha='right' if v<-.15 else 'left',va='center',fontsize=9.3)
    ax.axvline(0,color=GREY,lw=.8)
    ax.set_xlim(-1.03,.5)
    ax.set_xticks([-.8,-.4,0,.4])
    ax.set_yticks(range(len(rho)),rho.keys())
    ax.tick_params(axis='y',length=0)
    ax.invert_yaxis()
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_xlabel(r'Spearman correlation $\rho$')
    ax=d.axes(108,18,53,47)
    data=f3['award_recall']
    for i,(a,b) in enumerate(data.values()):
        ax.plot([a,b],[i,i],color=GREY,lw=1)
        ax.plot(a,i,'o',mfc=SEA,mec=GREEN,ms=6)
        ax.plot(b,i,'s',mfc=CLAY,mec=BROWN,ms=5.6)
    ax.set_xlim(.22,.86)
    ax.set_xticks([.3,.4,.5,.6,.7,.8])
    ax.set_yticks(range(len(data)),data.keys())
    ax.invert_yaxis()
    ax.set_ylim(4.65,-.6)
    ax.set_xlabel('Share recovered')
    ax.spines[['left','top','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    for x,m,fc,ec,s in [(108,'o',SEA,GREEN,'Top 100'),(136,'s',CLAY,BROWN,'Top 500')]:
        d.base.plot([x],[11],m,mfc=fc,mec=ec,ms=5.7)
        d.text(x+3,11,s,9.8,ha='left')
    save(d,'graph_results')

def draft_results():
    d=Drawing(82)
    panel(d,1,3,'a','Choosing the model weight')
    panel(d,86,3,'b','Test ranking quality')
    ax=d.axes(16,14,57,49)
    x=np.array(f4['alpha'])
    y=np.array(f4['validation_ndcg'])
    series(ax,x,y,SEA,GREEN,'o','Validation')
    guides(ax,.25)
    ax.plot(.25,.4389,'s',ms=6,mec=BROWN,mfc=CLAY,zorder=4)
    ax.set_xlabel(r'LambdaMART weight $\alpha$')
    ax.set_xticks([.2,.3,.4,.5,.6])
    ax.set_yticks([.42,.425,.43,.435,.44])
    ax.set_ylim(.42,.441)
    ax.text(.335,.439,'0.4389',color=BROWN,fontsize=9.7)
    ax.spines[['top','right']].set_visible(False)
    d.text(15,9,'Validation NDCG@10',9.9,ha='left')
    ax=d.axes(111,11,52,52)
    items=sorted([(v[0],k) for k,v in f4['test'].items() if k!='Hybrid'],reverse=True)
    for i,(v,k) in enumerate(items):
        fc,ec=(CLAY,BROWN) if i==0 else (SEA,GREEN) if i==1 else (BLUE,NAVY)
        ax.barh(i,v,color=fc,edgecolor=ec,height=.62,lw=.75)
        ax.text(v+.009,i,f'{v:.4f}',va='center',fontsize=9)
    ax.set_yticks(range(len(items)),[k for v,k in items])
    ax.tick_params(axis='y',length=0)
    ax.set_xlim(0,.545)
    ax.invert_yaxis()
    ax.spines[['right','top']].set_visible(False)
    ax.set_xticks([0,.1,.2,.3,.4,.5])
    ax.set_xlabel('Test NDCG@10')
    save(d,'draft_results')

def topic_results():
    d=Drawing(85)
    panel(d,1,3,'a','Matched directions')
    panel(d,87,3,'b','Gain from reranking')
    ax=d.axes(19,20,58,46)
    y=np.arange(5)
    for j,(fc,ec,m,lbl) in enumerate([(SEA,GREEN,'o','Zhu test'),(CLAY,BROWN,'s','Zhang full')]):
        ax.plot(e6['matches'][j],y+(j-.5)*.26,lw=0,ms=6,mfc=fc,mec=ec,marker=m,label=lbl)
    ax.set_yticks(y,e6['methods'])
    ax.set_xlim(0,2.3)
    ax.set_ylim(4.6,-.6)
    ax.set_xticks([0,.5,1,1.5,2])
    ax.set_xlabel('Matches@15')
    ax.spines[['right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='lower center',bbox_to_anchor=(.48,.995),ncol=2,frameon=False,fontsize=9.6,columnspacing=1,handlelength=1)
    ax=d.axes(108,20,54,46)
    for j,(fc,ec,mark,name,key) in enumerate([(SEA,GREEN,'o','vs. fusion','delta_fusion'),(BLUE,NAVY,'D','vs. citations','delta_citations')]):
        for i,(v,lo,hi) in enumerate(e6[key]):
            ax.errorbar(v,i+(j-.5)*.32,xerr=[[v-lo],[hi-v]],fmt=mark,mec=ec,mfc=fc,ms=5.5,lw=.95,capsize=2.7,ecolor=ec,label=name if i==0 else None)
    ax.set_yticks(range(3),e6['panels'])
    ax.set_ylim(2.48,-.48)
    ax.set_xticks([0,.4,.8,1.2])
    ax.set_xlim(-.09,1.31)
    ax.set_xlabel('Difference in Matches@15')
    guides(ax,0)
    ax.spines[['left','top','right']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='lower center',bbox_to_anchor=(.44,.995),ncol=2,frameon=False,fontsize=9.3,columnspacing=.9,handlelength=1.2)
    save(d,'topic_results')

if __name__=='__main__':
    for draw in [intro,corpus,task_views,credit,scoring,retrieval,blend,topic,matching,
                 graph_results,draft_results,topic_results]:
        draw()
