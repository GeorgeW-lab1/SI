#!/usr/bin/env python3
"""Independent Markovian road entities | George Wagenknecht.
Python 3.12+, standard library only. python markovian_road_map.py --self-test
Real road geometry can be imported from OpenStreetMap XML or downloaded by an
explicit UI action. Offline demo is synthetic. Signal cycles, traffic, speeds
when absent, and travel times are simulated, NOT live traffic or navigation advice.
Each entity compares actual whole-cycle time against its pre-cycle ETA and
previous cycle; paired future synthetic travel scenarios test a proposed personal
model against its incumbent. This fixed-leg A* proxy is not live route validation.
Turn restrictions, lane-specific phases, congestion interactions and conditional
access are not fully modeled; entities share geometry, not learned statistics.
"""
from __future__ import annotations
import argparse, csv, heapq, math, random, re, threading, queue, urllib.request
import xml.etree.ElementTree as ET
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache

EARTH=6371000.
COLORS=["#65d8ee","#ffad64","#c0a0ff","#f2d66c","#73e6a9","#ee93b9","#7faaff","#eeeeee"]
PROMPTS=("Complete sequentially", "Complete in minimum time", "Learned Markov exploration")
SPEEDS={"motorway":100,"trunk":80,"primary":60,"secondary":50,"tertiary":50,
        "residential":40,"unclassified":40,"living_street":15,"service":15,
        "motorway_link":50,"trunk_link":50,"primary_link":40,"secondary_link":40,"tertiary_link":40}

def meters(a,b):
    x,y=map(math.radians,a);u,v=map(math.radians,b)
    z=math.sin((u-x)/2)**2+math.cos(x)*math.cos(u)*math.sin((v-y)/2)**2
    return 2*EARTH*math.asin(math.sqrt(min(1,z)))

@dataclass(frozen=True)
class Edge:
    u:str;v:str;length:float;seconds:float;name:str

@dataclass(frozen=True)
class Signal:
    period:float=70.;green:float=35.;offset:float=0.
    def wait(self,t):
        phase=(t+self.offset)%self.period
        return 0. if phase<self.green else self.period-phase
    @property
    def expected(self):
        return (self.period-self.green)**2/(2*self.period)

class Graph:
    def __init__(self,nodes,edges,signals,name):
        self.nodes=nodes;self.signals=signals;self.name=name
        self.adj=defaultdict(dict)
        for e in edges:
            old=self.adj[e.u].get(e.v)
            if old is None or e.seconds<old.seconds:self.adj[e.u][e.v]=e
        # Keep largest strongly connected component to guarantee round trips.
        forward={u:list(self.adj[u]) for u in nodes};reverse={u:[] for u in nodes}
        for u,vs in forward.items():
            for v in vs:reverse[v].append(u)
        seen=set();order=[]
        for root in nodes:
            if root in seen:continue
            seen.add(root);stack=[(root,iter(forward[root]))]
            while stack:
                u,it=stack[-1]
                try:v=next(it)
                except StopIteration:order.append(u);stack.pop();continue
                if v not in seen:seen.add(v);stack.append((v,iter(forward[v])))
        seen=set();best=[]
        for root in reversed(order):
            if root in seen:continue
            q=[root];seen.add(root);component=[]
            while q:
                u=q.pop();component.append(u)
                for v in reverse[u]:
                    if v not in seen:seen.add(v);q.append(v)
            if len(component)>len(best):best=component
        if len(best)<3:raise ValueError("No usable strongly connected road segment")
        keep=set(best)
        self.nodes={u:nodes[u] for u in best}
        self.adj={u:{v:e for v,e in self.adj[u].items() if v in keep} for u in best}
        self.signals={u:s for u,s in signals.items() if u in keep}
        self.edges={(u,v):e for u,d in self.adj.items() for v,e in d.items()}
        self.maxspeed=max(e.length/e.seconds for e in self.edges.values())
        self.junctions=[u for u in best if len(set(forward[u]+reverse[u])&keep)>=3]
    def signal_wait(self,u,t):return self.signals[u].wait(t) if u in self.signals else 0.
    def expected_wait(self,u):return self.signals[u].expected if u in self.signals else 0.
    def astar(self,start,goal,t0=0.,learned=None,phase=True,signals=True):
        """Earliest-arrival A* for FIFO waits; static mean-signal-cost when phase=False."""
        if start==goal:return [start],0.
        learned=learned or {}
        def h(u):return meters(self.nodes[u],self.nodes[goal])/self.maxspeed
        cost={start:0.};parent={};heap=[(h(start),0.,start)]
        while heap:
            _,g,u=heapq.heappop(heap)
            if g!=cost[u]:continue
            if u==goal:
                path=[u]
                while u!=start:u=parent[u];path.append(u)
                return path[::-1],g
            wait=(self.signal_wait(u,t0+g) if phase else self.expected_wait(u)) if signals else 0.
            for v,e in self.adj[u].items():
                # Delays only slow vehicles, so nominal speed remains admissible.
                new=g+wait+max(e.seconds,learned.get((u,v),e.seconds))
                if new<cost.get(v,math.inf):
                    cost[v]=new;parent[v]=u;heapq.heappush(heap,(new+h(v),new,v))
        raise ValueError("No route")
    def choose_targets(self,n,home=None):
        pool=list(self.junctions or self.nodes)
        if len(pool)<n+1:pool=list(self.nodes)
        if len(pool)<n+1:raise ValueError("Not enough connected road nodes")
        if home is None:
            lat=sum(p[0] for p in self.nodes.values())/len(self.nodes)
            lon=sum(p[1] for p in self.nodes.values())/len(self.nodes)
            home=min(pool,key=lambda u:meters(self.nodes[u],(lat,lon)))
        targets=[home]
        while len(targets)<=n:
            candidates=set(pool)-set(targets)
            targets.append(max(candidates,key=lambda u:(min(meters(self.nodes[u],self.nodes[v]) for v in targets),u)))
        return targets

def speed(tags):
    raw=tags.get("maxspeed","");m=re.match(r"^\s*(\d+(?:\.\d+)?)\s*(mph)?\s*$",raw)
    if m:return max(5,min(130,float(m.group(1))*(1.609344 if m.group(2) else 1)))
    return SPEEDS.get(tags.get("highway"),35)

def parse_osm(data,name="Imported OpenStreetMap"):
    root=ET.fromstring(data);nodes={};signals={}
    for n in root.findall("node"):
        id=n.get("id");nodes[id]=(float(n.get("lat")),float(n.get("lon")))
        tags={x.get("k"):x.get("v") for x in n.findall("tag")}
        if tags.get("highway")=="traffic_signals" or tags.get("crossing:signals")=="yes":
            signals[id]=Signal(offset=random.Random(id).uniform(0,70))
    edges=[];used=set()
    for w in root.findall("way"):
        tags={x.get("k"):x.get("v") for x in w.findall("tag")}
        if tags.get("highway") not in SPEEDS:continue
        access=tags.get("motor_vehicle",tags.get("vehicle",tags.get("access","yes")))
        if access in ("no","private","agricultural","forestry"):continue
        ids=[n.get("ref") for n in w.findall("nd")]
        ow=tags.get("oneway","yes" if tags.get("junction")=="roundabout" or tags.get("highway")=="motorway" else "no")
        for a,b in zip(ids,ids[1:]):
            if a not in nodes or b not in nodes or a==b:continue
            length=meters(nodes[a],nodes[b])
            if length<.1:continue
            sec=length/(speed(tags)/3.6);name0=tags.get("name",tags["highway"])
            if ow!="-1":edges.append(Edge(a,b,length,sec,name0))
            if ow not in ("yes","1","true"):edges.append(Edge(b,a,length,sec,name0))
            used.update((a,b))
    if not edges:raise ValueError("No supported road ways in XML")
    return Graph({u:nodes[u] for u in used},edges,signals,name)

def demo_graph():
    # Deliberately invented geographic-like road segment, not a real locality.
    nodes={};edges=[];signals={};rng=random.Random(12)
    for y in range(7):
        for x in range(9):
            u=f"{x},{y}";nodes[u]=(-36.76+y*.00072,144.28+x*.00104+(.00012*math.sin(y+x)))
            if (x+y)%4==0:signals[u]=Signal(60+rng.randrange(30),30,rng.randrange(50))
    for y in range(7):
        for x in range(9):
            a=f"{x},{y}"
            for nx,ny in [(x+1,y),(x,y+1)]:
                if nx>=9 or ny>=7 or (rng.random()<.14 and x not in (0,8) and y not in (0,6)):continue
                b=f"{nx},{ny}";d=meters(nodes[a],nodes[b]);sec=d/(rng.choice([30,40,50,60])/3.6)
                edges.extend((Edge(a,b,d,sec,f"Demo road {y+1}"),Edge(b,a,d,sec,f"Demo road {y+1}")))
    return Graph(nodes,edges,signals,"SYNTHETIC DEMO — not a real map")

def plan_tour(g,targets,mode,learned,signals):
    # Exact Held-Karp ordering using static expected-delay edge costs. Dynamic
    # signal phase routing is recomputed at each actual intersection.
    n=len(targets)
    matrix=[[g.astar(u,v,learned=learned,phase=False,signals=signals)[1] for v in targets] for u in targets]
    seq=tuple(range(1,n))+(0,)
    def cost(order):return sum(matrix[i][j] for i,j in zip((0,)+order,order))
    @lru_cache(None)
    def best(i,mask):
        if not mask:return matrix[i][0],0
        return min((matrix[i][j]+best(j,mask^(1<<(j-1)))[0],j)
                   for j in range(1,n) if mask&(1<<(j-1)))
    mask=(1<<(n-1))-1;i=0;out=[]
    while mask:
        _,j=best(i,mask);out.append(j);mask^=1<<(j-1);i=j
    opt=tuple(out)+(0,);best.cache_clear()
    return (seq if mode==PROMPTS[0] else opt),cost(seq),cost(opt)

def tour_eta(g,targets,order,t,model,signals):
    """Phase-aware predicted elapsed seconds for a complete fixed-order tour."""
    start=t;u=targets[0];wait=0.
    for j in order:
        path,delta=g.astar(u,targets[j],t,model,True,signals)
        for x,y in zip(path,path[1:]):
            w=g.signal_wait(x,t) if signals else 0.
            wait+=w;t+=w+max(g.edges[x,y].seconds,model.get((x,y),0.))
        u=targets[j]
    return t-start,wait

def shadow_tour(g,targets,order,start,model,signals,noise,seed):
    """ Paired forward scenario, fixed A* path per leg, no learning or live RNG.
    Same edge/visit gets the same simulated stochastic delay in both policies.
    The live controller replans at intersections; this is a route-level proxy.
    """
    t=start;u=targets[0];wait=0.;visits=Counter()
    for j in order:
        path,_=g.astar(u,targets[j],t,model,True,signals)
        for x,y in zip(path,path[1:]):
            w=g.signal_wait(x,t) if signals else 0.
            key=x,y;visits[key]+=1
            r=random.Random(f"{seed}:{x}:{y}:{visits[key]}").random()
            t+=w+g.edges[key].seconds*(1+2*noise*r);wait+=w
        u=targets[j]
    return t-start,wait

def time_review(g,targets,prompt,signals,noise,a,t,seed,pairs=8):
    """Each entity's frozen incumbent vs proposed model; matched future scenarios.
    Accept only with enough out-of-sample edge forecasts and practical time gain.
    This descriptive gate is not a formal confidence interval or live traffic test.
    """
    r=dict(entity=a.id+1,cycle=a.cycles,sim_time_s=t,
           actual_cycle_s=a.last_cycle,predicted_cycle_s=a.cycle_eta,
           prediction_error_s=a.last_cycle-a.cycle_eta,
           previous_cycle_s=a.previous_cycle if a.previous_cycle else None,
           previous_cycle_gain_s=a.previous_cycle-a.last_cycle if a.previous_cycle else None,
           previous_cycle_gain_percent=100*(a.previous_cycle-a.last_cycle)/a.previous_cycle if a.previous_cycle else None,
           actual_wait_s=a.last_cycle_wait,predicted_wait_s=a.cycle_eta_wait,
           actual_drive_s=a.last_cycle-a.last_cycle_wait,
           predicted_drive_s=a.cycle_eta-a.cycle_eta_wait,
           forecast_count=len(a.errors),incumbent_mae_s=None,candidate_mae_s=None,
           shadow_pairs=0,incumbent_time_s=None,candidate_time_s=None,
           incumbent_wait_s=None,candidate_wait_s=None,mean_time_gain_s=None,
           gain_percent=None,wins=0,accepted=False,reason="Too few personal forecasts")
    if len(a.errors)<10:return r,None,None
    base=sum(x for x,y in a.errors)/len(a.errors)
    learned=sum(y for x,y in a.errors)/len(a.errors)
    r.update(incumbent_mae_s=base,candidate_mae_s=learned)
    candidate={k:max(g.edges[k].seconds,(a.time_sum[k]+2*g.edges[k].seconds)/(n+2))
               for k,n in a.edge_n.items() if n>=2}
    if learned>=base*.98:
        r["reason"]="No meaningful forecast improvement"
        return r,None,None
    proposal=plan_tour(g,targets,prompt,candidate,signals)
    rng=random.Random(f"{seed}:review:{a.id}:{a.cycles}")
    old_times=[];new_times=[];old_wait=[];new_wait=[]
    # Sample start phases with the same phase and noise in each paired scenario.
    max_period=max((x.period for x in g.signals.values()),default=70.)
    for i in range(pairs):
        phase=t if i==0 else t+rng.uniform(0,max_period)
        scenario=rng.getrandbits(64)
        b,bw=shadow_tour(g,targets,a.order,phase,a.approved,signals,noise,scenario)
        c,cw=shadow_tour(g,targets,proposal[0],phase,candidate,signals,noise,scenario)
        old_times.append(b);new_times.append(c);old_wait.append(bw);new_wait.append(cw)
    b=sum(old_times)/pairs;c=sum(new_times)/pairs;gain=b-c
    wins=sum(x>y for x,y in zip(old_times,new_times))
    accepted=gain>max(1.,.01*b) and wins>=math.ceil(.625*pairs)
    r.update(shadow_pairs=pairs,incumbent_time_s=b,candidate_time_s=c,
             incumbent_wait_s=sum(old_wait)/pairs,candidate_wait_s=sum(new_wait)/pairs,
             mean_time_gain_s=gain,gain_percent=100*gain/max(1e-9,b),
             wins=wins,accepted=accepted,
             reason="Accepted time gain" if accepted else "Abstained: insufficient time gain")
    return r,candidate if accepted else None,proposal if accepted else None

@dataclass
class Entity:
    id:int;node:str;rng:random.Random
    target:int=1;origin:int=0;order:tuple=();cursor:int=0
    covered:set=field(default_factory=set);cycles:int=0;cycle_start:float=0.
    last_cycle:float=0.;clock:float=0.;wait_total:float=0.;distance:float=0.
    previous_cycle:float=0.;cycle_wait_start:float=0.;last_cycle_wait:float=0.
    cycle_eta:float=0.;cycle_eta_wait:float=0.;last_review:dict=field(default_factory=dict)
    next_node:str|None=None;depart:float=0.;arrive:float=0.;edge_wait:float=0.
    edge_forecast:float=0.;edge_nominal:float=0.;edge_reference:float=0.;edge_duration:float=0.
    counts:Counter=field(default_factory=Counter);rows:Counter=field(default_factory=Counter)
    time_sum:Counter=field(default_factory=Counter);edge_n:Counter=field(default_factory=Counter)
    q:dict=field(default_factory=dict);approved:dict=field(default_factory=dict)
    target_hits:Counter=field(default_factory=Counter)
    target_steps:Counter=field(default_factory=Counter)
    leg_start:float=0.;nll:float=0.;pred_n:int=0;correct:int=0
    errors:list=field(default_factory=list);version:int=0
    review:str="Awaiting cycle";plan_seq:float=0.;plan_opt:float=0.
    path:deque=field(default_factory=lambda:deque(maxlen=90))

class Simulator:
    def __init__(self,g,targets,n=8,prompt=PROMPTS[1],signals=True,noise=.25,seed=42):
        self.g=g;self.targets=targets;self.prompt=prompt;self.signals=signals;self.noise=noise
        self.clock=0.;self.logs=[];self.cycles=[];self.reviews=[];self.seed=seed
        self.entities=[Entity(i,targets[0],random.Random(seed+100003*i)) for i in range(n)]
        for a in self.entities:
            a.path.append(a.node);self.plan(a)
    def plan(self,a,precomputed=None):
        a.order,a.plan_seq,a.plan_opt=precomputed or plan_tour(self.g,self.targets,self.prompt,a.approved,self.signals)
        a.cursor=0;a.target=a.order[0];a.origin=0
        a.cycle_eta,a.cycle_eta_wait=tour_eta(self.g,self.targets,a.order,a.cycle_start,a.approved,self.signals)
    def start_edge(self,a,t):
        g=self.g;goal=self.targets[a.target]
        path,_=g.astar(a.node,goal,t,a.approved,phase=True,signals=self.signals)
        planned=path[1];opts=list(g.adj[a.node]);wait=g.signal_wait(a.node,t) if self.signals else 0.
        if self.prompt==PROMPTS[2]:
            # Personal target-conditioned Q and A* continuation values for
            # exploratory choice, never another entity's model.
            # Retain a 70% A* exploitation floor to avoid aimless wandering.
            values=[]
            for v in opts:
                e=g.adj[a.node][v];est=max(e.seconds,a.approved.get((a.node,v),e.seconds))
                _,tail=g.astar(v,goal,t+wait+est,a.approved,True,self.signals)
                values.append(-.12*(est+tail)+a.q.get((a.target,a.node,v),0.))
            top=max(values);weights=[math.exp(max(-60,v-top)) for v in values]
            if a.rng.random()<.30:planned=a.rng.choices(opts,weights)[0]
        e=g.adj[a.node][planned];key=a.node,planned
        # Dirichlet categorical forecast, learned individually and pre-outcome.
        n=a.rows[a.target,a.node];probs=[(a.counts[a.target,a.node,v]+1)/(n+len(opts)) for v in opts]
        prediction=opts[max(range(len(opts)),key=lambda i:probs[i])]
        a.edge_forecast=max(e.seconds,(a.time_sum[key]+2*e.seconds)/(a.edge_n[key]+2))
        a.edge_nominal=e.seconds
        a.edge_reference=max(e.seconds,a.approved.get(key,e.seconds))
        # Individual simulated stochastic delay; no real traffic or signal control.
        a.edge_duration=e.seconds*(1+self.noise*a.rng.random()*2)
        a.next_node=planned;a.depart=t+wait;a.arrive=a.depart+a.edge_duration;a.edge_wait=wait
        a.nll-=math.log(probs[opts.index(planned)]);a.pred_n+=1;a.correct+=prediction==planned
    def finish_edge(self,a):
        u,v=a.node,a.next_node;t=a.arrive;g=self.g
        key=u,v;e=g.edges[key];target=a.target
        a.counts[target,u,v]+=1;a.rows[target,u]+=1
        if a.edge_n[key]>=2:
            # Time forecasts were both frozen before the actual edge duration.
            a.errors.append((abs(a.edge_reference-a.edge_duration),abs(a.edge_forecast-a.edge_duration)))
        a.edge_n[key]+=1;a.time_sum[key]+=a.edge_duration
        a.wait_total+=a.edge_wait;a.distance+=e.length;a.node=v;a.path.append(v);a.next_node=None
        arrived=v==self.targets[target]
        keyq=target,u,v;old=a.q.get(keyq,0.)
        future=0. if arrived else max((a.q.get((target,v,w),0.) for w in g.adj[v]),default=0.)
        # Relative timing penalty; reward service rather than simply moving.
        reward=(1. if arrived else 0.)-.005*(a.edge_wait+a.edge_duration)
        a.q[keyq]=old+.15*(reward+.95*future-old)
        self.logs.append((a.id+1,t,target,u,v,e.name,e.length,a.edge_wait,a.edge_duration,a.edge_forecast,a.version,arrived))
        if arrived:
            a.target_hits[target]+=1;a.target_steps[target]+=t-a.leg_start
            if target:a.covered.add(target)
            else:
                if len(a.covered)==len(self.targets)-1:
                    a.cycles+=1;a.previous_cycle=a.last_cycle;a.last_cycle=t-a.cycle_start
                    a.last_cycle_wait=a.wait_total-a.cycle_wait_start
                    old_version=a.version
                    result,candidate,proposal=time_review(g,self.targets,self.prompt,self.signals,self.noise,a,t,self.seed)
                    if candidate is not None:a.approved=candidate;a.version+=1
                    a.last_review=result;self.reviews.append({**result,"version_before":old_version,"version_after":a.version})
                    self.cycles.append((a.id+1,a.cycles,t,a.last_cycle,a.wait_total,old_version,
                                        a.cycle_eta,a.last_cycle_wait,a.cycle_eta_wait,
                                        a.last_cycle-a.cycle_eta,a.previous_cycle or None,a.version))
                    if result["shadow_pairs"]:
                        a.review=(f'{result["reason"]} | {result["wins"]}/{result["shadow_pairs"]} wins'
                                  f'\nTime: {result["incumbent_time_s"]:.1f} → {result["candidate_time_s"]:.1f}s'
                                  f'\nGain: {result["mean_time_gain_s"]:+.1f}s ({result["gain_percent"]:+.1f}%)'
                                  f'\nRed wait: {result["incumbent_wait_s"]:.1f} → {result["candidate_wait_s"]:.1f}s')
                    else:a.review=result["reason"]
                    a.cycle_start=t;a.cycle_wait_start=a.wait_total;a.covered.clear();a.errors.clear()
                    self.plan(a,proposal);a.leg_start=t;return
            a.origin=target;a.cursor=(a.cursor+1)%len(a.order);a.target=a.order[a.cursor];a.leg_start=t
    def advance(self,dt):
        end=self.clock+dt
        for a in self.entities:
            t=self.clock
            while t<end-1e-9:
                if a.next_node is None:self.start_edge(a,t)
                if a.arrive>end:break
                t=a.arrive;self.finish_edge(a)
            a.clock=end
        self.clock=end

class App(tk.Tk):
    def __init__(self):
        super().__init__();self.title("Geographic Markovian Road Simulator • George Wagenknecht")
        self.geometry("1360x840");self.minsize(1040,700)
        self.g=demo_graph();self.running=False;self.loading=False;self.responses=queue.Queue()
        self.n=tk.IntVar(value=8);self.nt=tk.IntVar(value=5);self.prompt=tk.StringVar(value=PROMPTS[1])
        self.signals=tk.BooleanVar(value=True);self.noise=tk.DoubleVar(value=.25);self.rate=tk.DoubleVar(value=35)
        self.bbox=tk.StringVar(value="144.275,-36.761,144.284,-36.755")
        self.slot=tk.IntVar(value=0);self.selected=tk.IntVar(value=1);self.note=""
        self.make_ui();self.reset();self.after(50,self.loop)
    def make_ui(self):
        self.configure(bg="#11212e");style=ttk.Style(self);style.theme_use("clam")
        style.configure(".",background="#1a2d3a",foreground="#e6f2fa",fieldbackground="#ffffff")
        # Dark application chrome, light input fields with true black text.
        for widget_style in ("TEntry", "TSpinbox", "TCombobox"):
            style.configure(widget_style, foreground="#000000", fieldbackground="#ffffff",
                            insertcolor="#000000", selectforeground="#000000",
                            selectbackground="#b9ddff")
            style.map(widget_style,
                      foreground=[("disabled", "#555555"), ("!disabled", "#000000")],
                      fieldbackground=[("disabled", "#e1e5e8"), ("readonly", "#ffffff"),
                                       ("!disabled", "#ffffff")],
                      selectforeground=[("!disabled", "#000000")],
                      selectbackground=[("!disabled", "#b9ddff")])
        # The combobox dropdown is a native Tk listbox, not a ttk field.
        self.option_add("*TCombobox*Listbox.foreground", "#000000")
        self.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.option_add("*TCombobox*Listbox.selectForeground", "#000000")
        self.option_add("*TCombobox*Listbox.selectBackground", "#b9ddff")
        style.configure("TButton",padding=6);style.configure("Treeview",background="#132635",fieldbackground="#132635",foreground="#eef7ff",rowheight=23)
        style.configure("Treeview.Heading",background="#294658",foreground="#eef7ff")
        top=ttk.Frame(self,padding=10);top.pack(fill="x")
        ttk.Label(top,text="GEOGRAPHIC ROAD TRANSIT",font=("Segoe UI",18,"bold")).pack(side="left")
        self.mapname=ttk.Label(top,text="");self.mapname.pack(side="right")
        body=ttk.Frame(self,padding=8);body.pack(fill="both",expand=True)
        left=ttk.Frame(body,padding=8);left.pack(side="left",fill="y")
        main=ttk.Frame(body);main.pack(side="left",fill="both",expand=True)
        right=ttk.Frame(body,padding=8);right.pack(side="right",fill="y")
        def title(parent,s):ttk.Label(parent,text=s,font=("Segoe UI",11,"bold")).pack(anchor="w",pady=(8,4))
        title(left,"Road section")
        ttk.Button(left,text="Import .osm XML",command=self.import_map).pack(fill="x")
        ttk.Button(left,text="Synthetic demo",command=self.use_demo).pack(fill="x",pady=4)
        ttk.Label(left,text="Bounds W,S,E,N (degrees)").pack(anchor="w")
        ttk.Entry(left,textvariable=self.bbox,width=32).pack(fill="x")
        ttk.Button(left,text="Download OSM segment",command=self.download).pack(fill="x",pady=4)
        ttk.Label(left,text="Example bounds: Bendigo area.\nEdit bounds for any small region.\n© OpenStreetMap contributors",wraplength=235).pack(anchor="w")
        title(left,"Entities & targets")
        for text,var,lo,hi in [("Entities",self.n,1,32),("Targets",self.nt,1,10),("Click target slot",self.slot,0,10)]:
            row=ttk.Frame(left);row.pack(fill="x");ttk.Label(row,text=text).pack(side="left")
            ttk.Spinbox(row,from_=lo,to=hi,textvariable=var,width=6).pack(side="right")
        ttk.Label(left,text="Pause and click map to replace\nslot 0 (Home) or target 1–10.",wraplength=235).pack(anchor="w",pady=4)
        title(left,"Prompt instigation")
        ttk.Combobox(left,textvariable=self.prompt,values=PROMPTS,state="readonly",width=28).pack(fill="x")
        ttk.Checkbutton(left,text="Include traffic-light waiting",variable=self.signals).pack(anchor="w",pady=3)
        ttk.Label(left,text="Simulated traffic variability").pack(anchor="w")
        ttk.Scale(left,from_=0,to=.8,variable=self.noise).pack(fill="x")
        ttk.Button(left,text="Apply prompt / reset entities",command=self.reset).pack(fill="x",pady=6)
        ttk.Button(left,text="Export CSV",command=self.export).pack(fill="x")
        ttk.Label(left,text="Signal locations from map;\nphase timing is simulated.\nNot live traffic or navigation.",foreground="#a6c5d4",wraplength=235).pack(anchor="w",pady=8)
        bar=ttk.Frame(main);bar.pack(fill="x",pady=4)
        self.startbtn=ttk.Button(bar,text="Start",command=self.toggle);self.startbtn.pack(side="left")
        ttk.Button(bar,text="Step +1 s",command=self.step).pack(side="left",padx=4)
        ttk.Label(bar,text="Simulation speed").pack(side="left",padx=4)
        ttk.Scale(bar,from_=1,to=120,variable=self.rate).pack(side="left",fill="x",expand=True)
        self.canvas=tk.Canvas(main,bg="#102331",highlightthickness=0);self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda e:self.draw_base());self.canvas.bind("<Button-1>",self.click)
        self.status=ttk.Label(main,text="",wraplength=700);self.status.pack(fill="x",pady=5)
        title(right,"Independent entities")
        self.table=ttk.Treeview(right,columns=("id","to","cycles","last","gain"),show="headings",height=6)
        for k,t,w in [("id","ID",30),("to","To",38),("cycles","Cycles",46),("last","Last s",65),("gain","Gain s",65)]:
            self.table.heading(k,text=t);self.table.column(k,width=w,anchor="center")
        self.table.pack();self.table.bind("<<TreeviewSelect>>",self.select)
        ttk.Label(right,text="Gain s = paired epilogue time saving",foreground="#a6c5d4").pack(anchor="w")
        title(right,"Selected entity")
        self.detail=ttk.Label(right,text="",font=("Consolas",10),justify="left");self.detail.pack(anchor="w")
        title(right,"Personal target statistics")
        self.stats=ttk.Label(right,text="",font=("Consolas",9),justify="left");self.stats.pack(anchor="w")
        title(right,"Personal time epilogue")
        self.review=ttk.Label(right,text="",wraplength=255,justify="left");self.review.pack(anchor="w")
    def install(self,g):
        self.running=False
        if len(g.nodes)<2:
            messagebox.showerror("Map", "Segment has too few connected nodes");return
        # Build the new simulation before replacing the displayed graph.
        try:
            nt=min(int(self.nt.get()),len(g.nodes)-1)
            if nt<1:raise ValueError("Choose at least one target")
            n=int(self.n.get())
            if not 1<=n<=32 or nt>10:raise ValueError("Choose 1–32 entities and 1–10 targets")
            targets=g.choose_targets(nt)
            sim=Simulator(g,targets,n,self.prompt.get(),self.signals.get(),float(self.noise.get()))
        except Exception as ex:messagebox.showerror("Map",str(ex));return
        self.nt.set(nt);self.g=g;self.sim=sim;self.selected.set(1)
        self.startbtn.config(text="Start");self.mapname.config(text=g.name);self.note="";self.draw_base()
    def use_demo(self):self.install(demo_graph())
    def import_map(self):
        path=filedialog.askopenfilename(filetypes=[("OSM XML","*.osm *.xml"),("All files","*.*")])
        if not path:return
        try:
            with open(path,"rb") as f:data=f.read(30_000_001)
            if len(data)>30_000_000:raise ValueError("Use a smaller XML segment (max 30 MB)")
            self.install(parse_osm(data,"Imported OSM road segment"))
        except Exception as e:messagebox.showerror("Import failed",str(e))
    def download(self):
        if self.loading:return
        try:
            w,s,e,n=map(float,self.bbox.get().split(","))
            if not (-180<=w<e<=180 and -85<=s<n<=85 and (e-w)*(n-s)<=.0025):
                raise ValueError("Use W,S,E,N in a small bounding box (max 0.0025 square degrees)")
        except Exception as ex:messagebox.showerror("Invalid bounds",str(ex));return
        self.loading=True;self.running=False;self.note="Downloading selected public OSM segment..."
        def work():
            try:
                url=f"https://api.openstreetmap.org/api/0.6/map?bbox={w},{s},{e},{n}"
                req=urllib.request.Request(url,headers={"User-Agent":"MarkovianRoadSimulator/1.0 (user-selected map export)"})
                with urllib.request.urlopen(req,timeout=25) as res:data=res.read(30_000_001)
                if len(data)>30_000_000:raise ValueError("Select a smaller area")
                self.responses.put((parse_osm(data,"OpenStreetMap — downloaded segment"),None))
            except Exception as ex:self.responses.put((None,str(ex)))
        threading.Thread(target=work,daemon=True).start()
    def reset(self,targets=None):
        try:
            n=int(self.n.get());nt=int(self.nt.get())
            if not 1<=n<=32 or not 1<=nt<=10:raise ValueError("Choose 1–32 entities and 1–10 targets")
            targets=targets or self.g.choose_targets(nt)
            self.sim=Simulator(self.g,targets,n,self.prompt.get(),self.signals.get(),float(self.noise.get()))
        except Exception as e:messagebox.showerror("Settings",str(e));return
        self.running=False;self.startbtn.config(text="Start");self.selected.set(1)
        self.mapname.config(text=self.g.name);self.note="";self.draw_base()
    def toggle(self):
        self.running=not self.running;self.startbtn.config(text="Pause" if self.running else "Start")
    def step(self):
        self.running=False;self.startbtn.config(text="Start");self.sim.advance(1);self.draw_live()
    def select(self,event=None):
        try:self.selected.set(int(self.table.selection()[0]));self.draw_live()
        except (IndexError,ValueError):pass
    def coordinates(self):
        # Local equirectangular projection with aspect preservation.
        cv=self.canvas;lat0=sum(p[0] for p in self.g.nodes.values())/len(self.g.nodes)
        lon0=sum(p[1] for p in self.g.nodes.values())/len(self.g.nodes)
        pts={u:((lon-lon0)*math.cos(math.radians(lat0)),lat0-lat) for u,(lat,lon) in self.g.nodes.items()}
        xs=[p[0] for p in pts.values()];ys=[p[1] for p in pts.values()]
        w=max(50,cv.winfo_width());h=max(50,cv.winfo_height())
        sc=min((w-50)/max(1e-9,max(xs)-min(xs)),(h-50)/max(1e-9,max(ys)-min(ys)))
        x0=w/2-sc*(max(xs)+min(xs))/2;y0=h/2-sc*(max(ys)+min(ys))/2
        return {u:(x0+x*sc,y0+y*sc) for u,(x,y) in pts.items()}
    def draw_base(self):
        if not hasattr(self,"sim"):return
        self.xy=self.coordinates();cv=self.canvas;cv.delete("all")
        seen=set()
        for (u,v),e in self.g.edges.items():
            key=frozenset((u,v))
            if key in seen:continue
            seen.add(key);cv.create_line(*self.xy[u],*self.xy[v],fill="#3a5668",width=3)
            if (v,u) not in self.g.edges:cv.create_line(*self.xy[u],*self.xy[v],fill="#7897a6",width=1,arrow="last")
        for i,u in enumerate(self.sim.targets):
            x,y=self.xy[u];cv.create_oval(x-11,y-11,x+11,y+11,fill="#1a795a" if i else "#266b95",outline="#d8f6ff",width=1)
            cv.create_text(x+15,y-14,text="H" if i==0 else f"T{i}",fill="#ffffff",font=("Segoe UI",10,"bold"))
        cv.create_text(10,10,anchor="nw",text="N ↑  •  H = Home   •   Red / green = simulated lights",fill="#a4c6d2")
        self.draw_live()
    def draw_live(self):
        if not hasattr(self,"sim"):return
        c=self.canvas;c.delete("live");s=self.sim
        a=s.entities[min(len(s.entities)-1,max(0,self.selected.get()-1))]
        # Path recommendation from next actual node and phase.
        start=a.next_node or a.node
        path,_=self.g.astar(start,s.targets[a.target],a.arrive if a.next_node else s.clock,a.approved,True,s.signals)
        if len(path)>1:c.create_line(*[z for u in path for z in self.xy[u]],fill="#e9d567",dash=(5,3),width=2,tags="live")
        for u,sig in self.g.signals.items():
            x,y=self.xy[u];color="#e76570" if s.signals and sig.wait(s.clock)>0 else "#6be5a3"
            c.create_rectangle(x-3,y-3,x+3,y+3,fill=color,outline="",tags="live")
        for ent in s.entities:
            color=COLORS[ent.id%len(COLORS)]
            if len(ent.path)>1:c.create_line(*[z for u in ent.path for z in self.xy[u]],fill=color,stipple="gray50",width=1,tags="live")
            x,y=self.xy[ent.node]
            if ent.next_node and s.clock>ent.depart:
                f=min(1.,max(0.,(s.clock-ent.depart)/max(.0001,ent.arrive-ent.depart)))
                x2,y2=self.xy[ent.next_node];x+=(x2-x)*f;y+=(y2-y)*f
            ang=ent.id*2.39996;x+=3*math.cos(ang);y+=3*math.sin(ang)
            c.create_oval(x-5,y-5,x+5,y+5,fill=color,outline="white" if ent is a else color,tags="live")
            id=str(ent.id+1);gain=ent.last_review.get("mean_time_gain_s")
            vals=(id,"H" if ent.target==0 else f"T{ent.target}",ent.cycles,f"{ent.last_cycle:.1f}" if ent.cycles else "—",
                  "—" if gain is None else f"{gain:+.1f}")
            if self.table.exists(id):self.table.item(id,values=vals)
            else:self.table.insert("","end",iid=id,values=vals)
        for id in self.table.get_children():
            if int(id)>len(s.entities):self.table.delete(id)
        plan=" → ".join("H" if i==0 else f"T{i}" for i in (0,)+a.order)
        self.detail.config(text=f"Entity {a.id+1}    {len(a.covered)}/{len(s.targets)-1} serviced\nFull cycles     {a.cycles}\nCycle elapsed   {s.clock-a.cycle_start:.1f}s\nCycle ETA       {a.cycle_eta:.1f}s\nDistance        {a.distance/1000:.2f}km\nChoice accuracy {a.correct/max(1,a.pred_n):.1%}\nMean log loss   {a.nll/max(1,a.pred_n):.3f}\nPersonal Q      {len(a.q)}\nKnowledge ver   {a.version}\nSequential est  {a.plan_seq:.1f}s\nOptimized est   {a.plan_opt:.1f}s")
        lines=["Target   Hits   Mean s"]
        for i in range(len(s.targets)):
            n=a.target_hits[i];avg=a.target_steps[i]/n if n else 0
            lines.append(f"{'Home' if i==0 else 'T'+str(i):<6} {n:>5} {avg:>8.1f}")
        self.stats.config(text="\n".join(lines))
        r=a.last_review
        if r:
            prev="—" if r["previous_cycle_s"] is None else f'{r["previous_cycle_s"]:.1f}s'
            actual_gain=r["previous_cycle_gain_s"]
            gaintext="—" if actual_gain is None else f"{actual_gain:+.1f}s"
            text=(f'Actual / ETA: {r["actual_cycle_s"]:.1f} / {r["predicted_cycle_s"]:.1f}s'
                  f'\nPrevious: {prev} | gain {gaintext}\nETA error: {r["prediction_error_s"]:+.1f}s'
                  f'\nRed wait actual: {r["actual_wait_s"]:.1f}s'
                  f'\n{a.review}')
        else:text="Awaiting complete target cycle."
        self.review.config(text=text)
        self.status.config(text=f"{self.note or plan}  |  simulated {s.clock:.1f}s  |  {len(self.g.nodes)} nodes  |  {len(self.g.signals)} lights")
    def click(self,event):
        if self.running or self.loading:return
        try:
            slot=int(self.slot.get());targets=list(self.sim.targets)
            if not 0<=slot<len(targets):raise ValueError("Target slot outside selected target count")
            u=min(self.xy,key=lambda u:math.hypot(event.x-self.xy[u][0],event.y-self.xy[u][1]))
            if u in targets and u!=targets[slot]:raise ValueError("Select a distinct node")
            targets[slot]=u;self.reset(targets)
        except Exception as e:messagebox.showerror("Target selection",str(e))
    def loop(self):
        try:
            g,error=self.responses.get_nowait();self.loading=False
            if error:self.note="Download failed; import .osm instead";messagebox.showerror("OSM download",error)
            else:self.install(g)
        except queue.Empty:pass
        if self.running:self.sim.advance(float(self.rate.get())*.05)
        self.draw_live();self.after(50,self.loop)
    def export(self):
        p=filedialog.asksaveasfilename(defaultextension=".csv",initialfile="road_transitions.csv")
        if not p:return
        try:
            with open(p,"w",newline="",encoding="utf-8") as f:
                w=csv.writer(f);w.writerow(["entity","sim_time_s","target","from_node","to_node","road","metres","red_wait_s","travel_s","predicted_travel_s","knowledge_version","service_arrival"]);w.writerows(self.sim.logs)
            with open(p.rsplit(".",1)[0]+"_cycles.csv","w",newline="",encoding="utf-8") as f:
                w=csv.writer(f);w.writerow(["entity","cycle","sim_time_s","duration_s","cumulative_wait_s","knowledge_version_before",
                                                                  "predicted_cycle_s","cycle_wait_s","predicted_cycle_wait_s","prediction_error_s","previous_cycle_s","knowledge_version_after"]);w.writerows(self.sim.cycles)
            if self.sim.reviews:
                with open(p.rsplit(".",1)[0]+"_epilogues.csv","w",newline="",encoding="utf-8") as f:
                    w=csv.DictWriter(f,fieldnames=list(self.sim.reviews[0]));w.writeheader();w.writerows(self.sim.reviews)
        except OSError as ex:messagebox.showerror("Export failed",str(ex))

def self_test():
    g=demo_graph();targets=g.choose_targets(5)
    opt,seq,minimum=plan_tour(g,targets,PROMPTS[1],{},True)
    assert minimum<=seq and set(opt)==set(range(6)) and opt[-1]==0
    # FIFO check: departure at red waits until green.
    signal=Signal(60,30,0);assert signal.wait(35)==25 and signal.wait(60)==0
    for u in targets:
        for v in targets:
            path,t=g.astar(u,v,17,{},True,True)
            clock=17.
            for x,y in zip(path,path[1:]):clock+=g.signal_wait(x,clock)+g.edges[x,y].seconds
            assert abs(clock-17-t)<1e-6
    sim=Simulator(g,targets,3,noise=.2)
    sim.advance(4000);assert all(a.cycles>0 for a in sim.entities)
    assert sim.entities[0].counts is not sim.entities[1].counts
    assert sim.entities[0].q is not sim.entities[1].q
    assert sim.entities[0].time_sum is not sim.entities[1].time_sum
    assert sim.entities[0].rng is not sim.entities[1].rng
    assert all(row[7]>=0 for row in sim.logs)
    assert len(sim.reviews)==len(sim.cycles)
    for r in sim.reviews:
        assert abs(r["actual_cycle_s"]-r["actual_wait_s"]-r["actual_drive_s"])<1e-7
        assert r["actual_cycle_s"]>=r["actual_wait_s"]>=0
        if r["accepted"]:
            assert r["mean_time_gain_s"]>0 and r["candidate_time_s"]<r["incumbent_time_s"]
            assert r["version_after"]==r["version_before"]+1
        else:assert r["version_before"]==r["version_after"]
    assert all(a.last_review["entity"]==a.id+1 for a in sim.entities)
    print("Time epilogues:",len(sim.reviews),"paired comparisons:",sum(r["shadow_pairs"]>0 for r in sim.reviews),
          "accepted:",sum(r["accepted"] for r in sim.reviews))
    xml=b"""<osm><node id="1" lat="0" lon="0"><tag k="highway" v="traffic_signals"/></node><node id="2" lat="0" lon=".001"/><node id="3" lat=".001" lon=".001"/><way id="9"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/><tag k="maxspeed" v="30"/></way></osm>"""
    real=parse_osm(xml,"XML fixture");assert len(real.nodes)==3 and len(real.edges)==3 and "1" in real.signals
    print("PASS: OSM XML, directed edges, signals, time-dependent A*, independent entity statistics and complete tours.")
    print("Demo expected sequential/optimal seconds:",round(seq,1),round(minimum,1))
    print("Independent cycles:",[a.cycles for a in sim.entities])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");args=p.parse_args()
    if args.self_test:self_test()
    else:App().mainloop()
