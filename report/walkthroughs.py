"""Numerical examples for the paper. All diagrams use the report's print dimensions."""
import numpy as np
from report_art import (Drawing, INK, GREY, SUBTLE, SILVER, CLAY, BROWN, BLUE, NAVY,
                        SEA, GREEN, PAPER, guides, series)
from figure_tools import data, mark, pointer, outline, edge, matrix, array

NAMES = "ABCDE"
LINKS = ("BA", "CA", "DB", "DC", "EB", "ED")


def adjacency():
    return np.array([[int(i+j in LINKS) for j in NAMES] for i in NAMES])


def editions():
    d = Drawing(65)
    for x, s in [(0, "a"), (53, "b"), (108, "c")]:
        d.panel(x+.4, 3, s)
    for x, s in [(25, "Two records"), (78, "One paper"), (140, "Visible links")]:
        d.text(x, 4, s)
    a = {"D":(24,14), "A":(9.5,33), "A′":(39.2,33), "B":(9.5,53), "C":(39.2,53)}
    b = {"D":(78,14), "A":(78,33), "B":(61,53), "C":(95,53)}
    yrs = {"D":2021, "A":2019, "A′":2020, "B":2017, "C":2018}
    for xy, pairs in [(a, [("D","A"),("D","A′"),("A","B"),("A′","C")]),
                      (b, [("D","A"),("A","B"),("A","C")])]:
        for i, j in pairs:
            edge(d, xy[i], xy[j], BROWN if j=="C" else INK, .91, radius=3)
        for key, (x,y) in xy.items():
            d.dot(x, y, 3, SEA if key.startswith("A") else "white")
            d.text(x, y, key, 10.1)
            if key in "BC":
                d.text(x, y+6.4, yrs[key], 9.5, GREY)
            else:
                d.text(x+(7.9 if key!="A′" else -7.9), y, yrs[key], 9.5, GREY)
    d.text(72.1, 23.6, 2021, 9.8)
    d.text(62.4, 41.6, 2019, 9.8)
    d.text(94.1, 41.6, 2020, 9.8, BROWN)
    d.arrow((47.2, 33), (55.4, 33))
    d.arrow((101, 33), (109, 33))
    dates = np.arange(2018, 2022)
    observed = dates[:, None] >= np.array([2019,2020,2021])
    matrix(d, 124.1, 17, observed.astype(int), 13.3, 8.6,
           rows=dates, cols=[r"$A\!\to\! B$",r"$A\!\to\! C$", r"$D\!\to\! A$"],
           fills=[["white" if not v else [SEA,CLAY,BLUE][j] for j,v in enumerate(row)]
                  for row in observed], grid="#aaaaaa", fs=10.1)
    outline(d,124.1,25.6,39.9,8.6,GREEN)
    d.text(143.8,58.4,"Year of search", 10.4)
    return d


def pagerank():
    d = Drawing(96)
    adj = adjacency()
    deg = adj.sum(axis=1)
    # A random restart from a dangling paper has the same distribution as teleportation.
    P = np.divide(adj, deg[:,None], out=np.full(adj.shape,.2), where=deg[:,None]>0)
    history = [np.full(5,.2)]
    for _ in range(60):
        history.append(.85*(history[-1] @ P) + .15/5)
    hist = np.asarray(history)
    assert np.allclose(hist.sum(axis=1),1) and np.allclose(hist[-1],hist[-2])
    d.panel(.45,3,"a")
    d.text(30,4,r"Reference step $P$")
    matrix(d, 10.6, 14.4, [[f"{v:g}" for v in row] for row in P],8.1,6.55,
           rows=NAMES,cols=NAMES,fs=9.9,grid="#999999",
           fills=[[BLUE if i==0 else ("white" if not v else SEA if v==1 else CLAY)
                   for v in row] for i,row in enumerate(P)])
    d.panel(55,3,"b")
    d.text(112,4,"First update")
    d.text(74.7,10.7,r"$P^{\mathsf{T}}p^{(0)}$",11)
    d.text(109.6,10.7,"Restart",9.8)
    d.text(150.3,10.7,r"$p^{(1)}$",11)
    for x, w, vect, code in [(66.4,16.6,hist[0] @ P, SEA), (101.5,16.2,hist[0], BLUE),
                             (141.2,18.4,hist[1],SEA)]:
        array(d,x,14.4,[f"{v:.3f}" for v in vect], w,6.55,10.4,
              code={(0,0):code})
    d.text(92.2,30.8,r"$+0.15$",11.2)
    d.text(132,30.8,"$=$",14)
    d.text(60.15,30.8,r"$0.85$",10.4)
    d.panel(.45,53.8,"c")
    ax=d.axes(15.3,54.5,91,29.3)
    styles=[(SEA,GREEN,"o"), (CLAY,BROWN,"s"), (BLUE,NAVY,"^"),
            ("white",NAVY,"v"), (PAPER,GREY,"D")]
    for idx, (fc,ec,shape) in enumerate(styles):
        series(ax, range(13), hist[:13,idx], fc,ec,shape,NAMES[idx],size=3.5,lw=1.34, markevery=(idx%2,2) if idx in (2,3) else 1)
    ax.set(xlim=(-.25,12.25),ylim=(-.005,.463),xticks=range(0,13,2),
           yticks=[0,.1,.2,.3,.4],xlabel="Iteration",ylabel="Probability")
    pointer(ax,"0.404",(1,.404),(3.5,.31),-.23, size=9.5)
    d.panel(110.8,53.8,"d")
    d.text(142,54,"Long-run probabilities",10.15)
    for i,v in enumerate(hist[-1]):
        y=62.6+6.53*i
        d.text(117.3,y,NAMES[i],9.85)
        fc,ec,shape=styles[i]
        d.base.plot(112.5,y,shape,ms=4.7,mec=ec,mfc=fc,mew=.72,zorder=6)
        d.box(122.6,y-1.63,71*v,3.26,fc,ec,lw=.64)
        d.text(163.8,y,f"{v:.3f}",9.45,ha="right")
    return d


def authority():
    """Show the two roles in HITS, followed by undirected core peeling."""
    d = Drawing(92)
    adj = adjacency()
    values = [np.ones(5,int)]
    for m in [adj.T, adj, adj.T]:
        values.append(m @ values[-1])
    xs = [12, 58.5, 105, 151.5]
    d.panel(.45,3,"a")
    for i, (x, scores) in enumerate(zip(xs,values)):
        d.text(x+1,4.5,["Hubs","Authorities","Hubs","Authorities"][i],10.25)
        for j,v in enumerate(scores):
            y = 13.4+8.45*j
            d.dot(x,y,2.98,(SEA if i%2 else BLUE) if v else "white")
            d.text(x,y,str(v),9.6)
            d.text(x+5,y,NAMES[j],9.45,ha="left")
        if i==3:
            continue
        d.text(x+23.4,4.5,["$A^{\\mathsf{T}}$", "$A$", "$A^{\\mathsf{T}}$"][i],10.75)
        for v,u in zip(*np.where(adj if i%2==0 else adj.T)):
            y1, y2 = 13.4+8.45*v, 13.4+8.45*u
            highlight = u==1 and i==2
            d.arrow((x+9,y1),(x+42.9,y2), color=BROWN if highlight else GREY,
                    lw=1.25 if highlight else .63, length=1.74,width=1.03)
    for i,(keep,desc) in enumerate([("ABCDE","Minimum degree 2"),
                                    ("BD","Remove A, C and E"),("","Remove B and D")]):
        x=11.5+55*i
        d.panel(x-11,55,"bcd"[i])
        d.text(x+15.65,55.4,desc,10.15)
        points=dict(A=(x,74),B=(x+13.2,64),C=(x+13.2,84),D=(x+25.5,80.1),E=(x+36.5,64))
        for a,b in LINKS:
            fresh = a in keep and b in keep
            edge(d, points[a], points[b], INK if fresh else SILVER, .75,2.8,
                 False,"-" if fresh else (0,(2,1.8)))
        for key,(xx,yy) in points.items():
            present = key in keep
            degree = sum(key in pair and set(pair)<=set(keep) for pair in LINKS)
            d.dot(xx,yy,2.88, CLAY if present and degree<3 else SEA if present else "white",
                  INK if present else SILVER)
            d.text(xx,yy,key,9.5,INK if present else SILVER)
            if present:
                d.text(xx,yy+(5.6 if key in "ACD" else -5.4),str(degree),9.6)
    return d


def similarity():
    """One query term and four document lengths; unit vectors give a second ranking."""
    d=Drawing(85)
    freq=np.array([4,1,2,1])
    lengths=np.array([1,1,1,2])
    response=lambda f,r: 2.2*f/(f+1.2*(.25+.75*r))
    lexical=response(freq,lengths)
    d.panel(.4,3,"a")
    d.text(41,4.1,"Matching words")
    a=d.axes(13.5,10.5,55.5,40)
    t=np.linspace(0,6,101)
    for ratio,fc,ec,marker in [(1,SEA,GREEN,"o"),(2,CLAY,BROWN,"s")]:
        a.plot(t,response(t,ratio),lw=1.95,color=fc,label=[None,"Mean length","Twice the mean"][ratio])
        group=lengths==ratio
        mark(a,freq[group],lexical[group], fc,ec,marker,5.1)
    for x,y,lab in [(4.05,1.91,"A"),(.75,1.21,"B"),(2.,1.60,"C"),(1.18,.45,"D")]:
        a.text(x,y,lab,ha="center",va="center",fontsize=10.3)
    a.set(xlim=(-.1,6.18),ylim=(-.05,2.15),xticks=range(7), yticks=[0,.5,1,1.5,2],
          xlabel="Occurrences of the term",ylabel="Frequency factor")
    a.legend(frameon=False,loc="lower right",fontsize=9.4,handlelength=1.5,handletextpad=.45)
    d.panel(79,3,"b")
    d.text(123.5,4.1,"Comparing vector directions")
    a=d.axes(92.6,10.5,54,40)
    a.set_aspect("equal",adjustable="box")
    angles=np.array([70.,15.,33.,52.])
    x,y=np.cos(np.radians(angles)),np.sin(np.radians(angles))
    theta=np.linspace(0,np.pi/2,80)
    a.plot(np.cos(theta),np.sin(theta),color=SILVER,lw=.82)
    for i,(xx,yy) in enumerate(zip(x,y)):
        a.vlines(xx,0,yy,lw=.7,color=GREY,linestyle=(0,(3,2)))
        a.plot([0,xx],[0,yy],lw=1.07,color=NAVY if i!=1 else GREEN)
        mark(a,xx,yy, BLUE if i!=1 else SEA, NAVY if i!=1 else GREEN, size=5)
        a.text(xx+.088,yy+.069,"ABCD"[i],fontsize=10.3,va="center",ha="center")
    a.annotate("",xy=(1.02,0),xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=BROWN,lw=1.2))
    a.text(1.06,.075,"Draft",fontsize=9.7,ha="left")
    a.set(xlim=(-.04,1.395),ylim=(-.04,1.15),xticks=[0,.5,1],yticks=[0,.5,1],
          xlabel="Cosine with draft", ylabel="Second coordinate")
    d.panel(.4,67,"c")
    for j,(x0,lab,v) in enumerate([(34,"Keyword",lexical),(122,"Cosine",x)]):
        order=np.argsort(-v)
        d.text(x0-6,70,lab,10,ha="right")
        d.text(x0-6,78.5,"Score",9.8,GREY,ha="right")
        matrix(d,x0,66.5,[[NAMES[i] for i in order],[f"{v[i]:.2f}" for i in order]],
               10.2,7.3,fs=9.85,fills=[[SEA if i==1 else "white" for i in order]]*2)
    return d


def support():
    """Exact anchor supports for the four inputs of the blend illustration."""
    d=Drawing(89)
    refs=np.zeros((10,4),int)
    refs[:8,0]=1
    cosine=np.array([1.,.98,.95,.88,.86,.82,.8,.71,.59,.41])
    refs[[0,3,7,9],1]=1
    refs[[8,9],2]=1
    h=cosine@refs
    assert np.allclose(h,[7,3,1,0])
    d.panel(.4,3,"a")
    d.text(24,4,"Similarity to draft")
    d.text(16.5,10.9,"Anchor",9.6)
    d.text(36.3,10.9,"Cosine",9.6)
    d.panel(49.2,3,"b")
    d.text(74.5,4,"Cited candidates")
    d.panel(100.2,3,"c")
    d.text(135.2,4,"Contribution to support")
    for i,z in enumerate(cosine):
        y=17.85+5.78*i
        d.text(4.9,y,i+1,9.4,GREY)
        d.box(9.3,y-1.56,17*z,3.12,BLUE,NAVY,.61)
        d.text(36.4,y,f"{z:.2f}",9.6)
        d.arrow((42.4,y),(51.7,y),color=SUBTLE,lw=.55,length=1.46)
        d.arrow((94.6,y),(106,y),color=SUBTLE,lw=.55,length=1.46)
    colors=lambda j: [SEA,CLAY,BLUE,"white"][j]
    fills=[[colors(j) if a else "white" for j,a in enumerate(row)] for row in refs]
    matrix(d,53.2,14.96,refs,10,5.78,fs=9.5,cols="ABCD",fills=fills,grid="#aaa")
    vals=[["" if not z else f"{z:.2f}" for z in row] for row in refs*cosine[:,None]]
    matrix(d,107.5,14.96,vals,13.8,5.78,fs=9.5,cols="ABCD",fills=fills,grid="#aaa")
    outline(d,63.2,14.96,10,57.8,BROWN,.95)
    outline(d,121.3,14.96,13.8,57.8,BROWN,.95)
    for j in range(4):
        x=114.4+13.8*j
        d.arrow((x,73.85),(x,78.1),length=1.55)
    d.text(103,82.5,r"$h_i$",12)
    matrix(d,107.5,79.12,[[f"{z:.2f}" for z in h]],13.8,6.65,fs=10,
           fills=[[colors(j) for j in range(4)]])
    d.text(51,82.1,r"$h_B = 1.00+0.88+0.71+0.41 = 3.00$",11.4)
    return d


def gain():
    """Separate retrieval losses, positional discounts and normalization."""
    d=Drawing(88)
    true="ACXYZ"
    order="ABCDEFGHIJ"
    ideal="ACBDEFGHIJ"
    d.panel(.45,3,"a")
    d.text(25,4,"Bibliography")
    matrix(d,3,11,[list(true)],8.8,7.6,fs=10.4,fills=[[SEA,SEA,CLAY,CLAY,CLAY]])
    d.line((3,20.4),(3,22),(20.6,22),(20.6,20.4))
    d.line((21.7,20.4),(21.7,22),(47,22),(47,20.4))
    d.text(11.2,26.8,"Found",10)
    d.text(34.8,26.8,"Missed",10)
    d.text(24.9,34.5,r"$2/5 = 0.40$",11.2)
    d.panel(51.2,3,"b")
    d.text(123,4,"Rank among candidates")
    d.text(77.7,18.7,"Observed",10.3,ha="right")
    d.text(77.7,31.3,"Ideal",10.3,ha="right")
    for i,seq in enumerate((order,ideal)):
        matrix(d,80.2,15+i*12.6,[list(seq)],8.27,7.45,
               cols=range(1,11) if not i else None, fs=10,
               fills=[[SEA if a in true else "white" for a in seq]])
    for i,c in enumerate(order):
        d.line((84.335+8.27*i,22.45),(84.335+8.27*ideal.index(c),27.6),
               color=GREEN if c in true else SILVER,lw=1.1 if c in true else .54)
    d.panel(.45,42.4,"c")
    d.panel(82.6,42.4,"d")
    rank=np.arange(1,11)
    discount=1/np.log2(1+rank)
    a=d.axes(12.8,44.7,62.8,30.4)
    a.plot(rank,discount,lw=1.8,color=BLUE)
    mark(a,rank,discount,BLUE,NAVY,size=4.35)
    mark(a,[1,3],discount[[0,2]],SEA,GREEN,size=6.4)
    a.set(xlim=(.55,10.45),ylim=(0,1.12),xticks=rank,yticks=[0,.5,1],
          xlabel="Position",ylabel="Weight")
    pointer(a,"0.631",(2,discount[1]),(4.4,.93),-.22,size=9.7)
    pointer(a,"0.500",(3,.5),(4.8,.19),-.27,size=9.7)
    a=d.axes(97,44.7,65.2,30.4)
    for j,(seq,fc,ec,shape) in enumerate([(ideal,BLUE,NAVY,"s"),(order,SEA,GREEN,"o")]):
        cum=np.cumsum([c in true for c in seq]*discount)
        a.step(rank,cum,where="post",color=fc,lw=1.8)
        mark(a,rank,cum,fc,ec,shape,size=4.45)
    a.set(xlim=(.55,10.45),ylim=(.8,1.82),xticks=rank,yticks=[1,1.25,1.5,1.75],
          xlabel=r"Cutoff $k$",ylabel="Cumulative gain")
    a.text(6.9,1.737,"Ideal   1.631",ha="center",va="center",fontsize=9.5)
    a.text(6.9,1.328,"Observed   1.500",ha="center",va="center",fontsize=9.5)
    return d


def auc():
    """Compute the same probability by counting pairs and integrating the ROC curve."""
    talk=np.array([.54,.70,.84])
    poster=np.array([.38,.54,.63,.92])
    names=np.array(["U","V","W"])
    others=np.array(["J","K","L","M"])
    beats=talk[:,None]-poster
    points=(beats>0).astype(float)+.5*(beats==0)
    d=Drawing(73)
    d.panel(.4,3,"a")
    d.text(28,4,"Scores in one group",10.25)
    a=d.axes(6.1,12.6,41.6,43.6)
    a.set(xlim=(.30,1.),ylim=(-.6,1.6),xticks=[.4,.6,.8,1.],yticks=[],xlabel="Score")
    a.plot([.54,.54],[-.01,.81],color=GREY,lw=.7,dashes=(3,2))
    for xs,labels,fc,ec,m,yy,kind in [(talk,names,SEA,GREEN,"o",1,"Talks"),
                                     (poster,others,CLAY,BROWN,"s",0,"Posters")]:
        a.text(.33,yy+.39,kind,fontsize=9.4,va="center")
        mark(a,xs,np.full(xs.shape,yy),fc,ec,m,size=5.8)
        for x,s in zip(xs,labels):
            a.text(x,yy-.29,s,va="center",ha="center",fontsize=9.6,
                   bbox=dict(fc="white",ec="none",pad=.18))
    d.panel(51.1,3,"b")
    d.text(80,4,"Pairwise credit",10.25)
    d.text(78,13,"Poster",10.1)
    d.text(53.6,34.6,"Talk",10.1,rotation=90)
    fills=[[SEA if t==1 else BLUE if t>0 else "white" for t in row] for row in points]
    matrix(d,61.6,21.8,[[f"{t:g}" for t in row] for row in points],8.5,8.15,
           rows=names,cols=others,fills=fills,fs=10,grid="#aaa")
    for j,val in enumerate(points.sum(axis=1)):
        d.text(100.6,25.875+8.15*j,f"{val:g}",9.8)
    d.text(100.6,18.5,"Sum",9.5)
    d.text(80,55,r"$\frac{1.5+3+3}{3\,\times\,4}=0.625$",13)
    d.panel(106.7,3,"c")
    d.text(140.5,4,"Threshold curve",10.25)
    thresholds=np.r_[np.inf,np.unique(np.r_[talk,poster])[::-1]]
    X=np.array([(poster>=t).mean() for t in thresholds])
    Y=np.array([(talk>=t).mean() for t in thresholds])
    area=np.sum(np.diff(X)*(Y[1:]+Y[:-1])/2)
    assert np.isclose(area,points.mean())
    a=d.axes(120.5,12.6,42.1,43.6)
    a.set(xlim=(-.04,1.04),ylim=(-.04,1.04),xticks=[0,.5,1],yticks=[0,.5,1],
          xlabel="Share of posters",ylabel="Share of talks")
    a.fill_between(X,Y,color=SEA,alpha=.57)
    a.plot([0,1],[0,1],color=GREY,lw=.75,dashes=(3,2))
    a.plot(X,Y,color=GREEN,lw=1.12)
    mark(a,X,Y,SEA,GREEN,size=4.75)
    a.text(.63,.29,"Area\n0.625",va="center",ha="center",fontsize=10.5)
    return d
