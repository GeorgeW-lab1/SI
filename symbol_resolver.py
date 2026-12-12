import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math, random, csv, hashlib

SYMBOLS = ['A','B','C','D','E']
DATA = ['Memory','Thought','Perception','Language','Object']
A = [[.5,.5,.5,.5,.5],[.5,.5,.5,.5,.5],[.5,.5,.5,.5,.5],[.5,.5,.5,.5,.5],[.5,.5,.5,.5,.5]]

def provisional_associations(symbol, dataset):
    # Stable synthetic priors, not learned semantic relationships.
    return [0.10 + 0.25 * int.from_bytes(
        hashlib.sha256((symbol + "\0" + element).encode("utf-8")).digest()[:8],
        "big") / (2**64 - 1) for element in dataset]

def induce(symbols, dataset, associations, alpha, beta, gamma, context, draws=None):
    m,n = len(symbols),len(dataset)
    if draws is None:
        draws = ([[random.random() for _ in range(n)] for _ in range(m)], [random.random() for _ in range(m)])
    edges, samples = draws
    masked = [[v if edges[i][j] >= alpha else 0.0 for j,v in enumerate(row)] for i,row in enumerate(associations)]
    probabilities, outputs = [], []
    for i in range(m):
        logits = [beta*(masked[i][j]+context*sum(masked[k][j]/abs(k-i) for k in range(m) if k!=i)) if masked[i][j]>0 else -math.inf for j in range(n)] + [gamma]
        peak=max(logits)
        weights=[math.exp(v-peak) for v in logits]
        p=[v/sum(weights) for v in weights]
        probabilities.append(p)
        u = samples[i]
        selected = n
        for j, probability in enumerate(p):
            u -= probability
            if u < 0:
                selected = j
                break
        outputs.append((dataset+[None])[selected])
    return probabilities, outputs, masked

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Multi-symbol probabilistic resolver — live v2')
        self.geometry('1050x720')
        self.configure(bg='#101820')
        self.dataset=DATA[:]; self.associations=[r[:] for r in A]
        self.draws=None; self.draw_key=None; self.refresh_job=None
        style=ttk.Style(self); style.theme_use('clam')
        style.configure('.',background='#101820',foreground='#d9f5e5',fieldbackground='#20312f')
        style.configure('TButton',background='#25463c'); style.configure('Treeview',background='#172724',fieldbackground='#172724',foreground='#d9f5e5',rowheight=28)
        style.configure('Treeview.Heading',background='#25463c',foreground='white')
        ttk.Label(self,text='MULTI-SYMBOL // ASSOCIATIVE RESOLVER',font=('Consolas',18,'bold')).pack(pady=12)
        bar=ttk.Frame(self); bar.pack(fill='x',padx=16)
        ttk.Label(bar,text='Hardcoded symbol sequence:').pack(side='left')
        self.sequence=tk.StringVar(value='A B C D E')
        ttk.Entry(bar,textvariable=self.sequence,width=30).pack(side='left',padx=8)
        ttk.Button(bar,text='Load CSV',command=self.load).pack(side='right')
        controls=ttk.Frame(self); controls.pack(fill='x',padx=16,pady=8)
        self.params=[]
        for name,initial,maximum in [('Disconnection',.55,1),('Precision',1,10),('Null bias',1.5,10),('Context',.1,1)]:
            v=tk.DoubleVar(value=initial); self.params.append(v)
            row=ttk.Frame(controls); row.pack(fill='x')
            ttk.Label(row,text=name,width=18).pack(side='left')
            label=ttk.Label(row,text=f'{initial:.2f}',width=7); label.pack(side='right')
            ttk.Scale(row,from_=0,to=maximum,variable=v,command=lambda x,l=label:self.slider_changed(x,l)).pack(side='left',fill='x',expand=True)
        buttons=ttk.Frame(self); buttons.pack(fill='x',padx=16,pady=8)
        self.status=tk.StringVar(value='Built-in dataset'); ttk.Label(buttons,textvariable=self.status).pack(side='right')
        frame=ttk.Frame(self); frame.pack(fill='both',expand=True,padx=16)
        self.table=ttk.Treeview(frame,show='headings'); self.table.grid(row=0,column=0,sticky='nsew')
        for orient,axis in [('horizontal','x'),('vertical','y')]:
            sb=ttk.Scrollbar(frame,orient=orient,command=getattr(self.table,axis+'view')); self.table.configure(**{axis+'scrollcommand':sb.set}); sb.grid(row=1 if axis=='x' else 0,column=0 if axis=='x' else 1,sticky='ew' if axis=='x' else 'ns')
        frame.rowconfigure(0,weight=1); frame.columnconfigure(0,weight=1)
        self.table.tag_configure('null',foreground='#ff8d8d')
        self.output=tk.Text(self,height=6,bg='#081410',fg='#70f5a8',font=('Consolas',12),wrap='word'); self.output.pack(fill='x',padx=16,pady=12)
        self.sequence.trace_add("write", self.sequence_changed)
        for v in self.params:
            v.trace_add("write", self.sequence_changed)
        self.run_once()
    def sequence_changed(self, *args):
        if self.refresh_job is None:
            self.refresh_job = self.after_idle(self.refresh)

    def load(self):
        path=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if not path:return
        try:
            with open(path,encoding='utf-8-sig',newline='') as f:
                rows=list(csv.DictReader(f))
            if not rows or not {'symbol','element','weight'} <= rows[0].keys(): raise ValueError('CSV requires symbol,element,weight columns')
            symbols=list(dict.fromkeys(r['symbol'].strip() for r in rows)); data=list(dict.fromkeys(r['element'].strip() for r in rows))
            if not all(symbols+data): raise ValueError('Empty symbol or element')
            matrix=[[0.0]*len(data) for _ in symbols]
            for r in rows:
                w=float(r['weight']);
                if not math.isfinite(w) or not 0<=w<=1: raise ValueError('Weights must be between 0 and 1')
                matrix[symbols.index(r['symbol'].strip())][data.index(r['element'].strip())]=w
            self.source_symbols=symbols; self.dataset=data; self.associations=matrix; self.sequence.set(' '.join(symbols)); self.run_once()
        except Exception as e: messagebox.showerror('Dataset error',str(e))
    def slider_changed(self, value, label):
        label.configure(text=f"{float(value):.2f}")
        self.sequence_changed()

    def refresh(self):
        self.refresh_job=None
        self.run_once(resample=False)

    def run_once(self, resample=True):
        symbols=self.sequence.get().split(); source=getattr(self,'source_symbols',SYMBOLS)
        matrix=[self.associations[source.index(s)] if s in source else provisional_associations(s, self.dataset) for s in symbols]
        key=(tuple(symbols),tuple(self.dataset),tuple(tuple(r) for r in matrix))
        if resample or self.draws is None or key != self.draw_key:
            self.draws=([[random.random() for _ in self.dataset] for _ in symbols], [random.random() for _ in symbols])
            self.draw_key=key
        p,out,mask=induce(symbols,self.dataset,matrix,*(v.get() for v in self.params),draws=self.draws)
        cols=['symbol']+[f'p{i}' for i in range(len(self.dataset))]+['null','output']
        children = self.table.get_children()
        if children: self.table.delete(*children)
        self.table.configure(columns=cols)
        for c,title in zip(cols,['Input']+self.dataset+['NULL','Retrieved']):
            self.table.heading(c,text=title); self.table.column(c,width=110,anchor='center',stretch=False)
        for s,row,o in zip(symbols,p,out): self.table.insert('', 'end',values=[s]+[f'{v:.1%}' for v in row]+[o if o is not None else 'NULL'],tags=('null',) if o is None else ())
        self.output.delete('1.0','end'); self.output.insert('end','INPUT:  '+' | '.join(symbols)+'\nOUTPUT: '+' | '.join(o if o is not None else '∅' for o in out))
        self.status.set(f'{sum(s not in source for s in symbols)} provisional / {len(symbols)} symbols / {sum(o is None for o in out)} unresolved / {len(self.dataset)} elements')
if __name__=='__main__': App().mainloop()
