import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math, random, csv

SYMBOLS = ['A','B','C','D','E']
DATA = ['Memory','Thought','Perception','Language','Object']
A = [[.9,.2,.3,.1,.5],[.3,.9,.5,.2,.1],[.1,.4,.9,.3,.2],[.5,.1,.2,.9,.3],[.2,.3,.1,.5,.9]]

def induce(symbols, dataset, associations, alpha, beta, gamma, context):
    m,n = len(symbols),len(dataset)
    masked = [[v if random.random() >= alpha else 0.0 for v in row] for row in associations]
    probabilities, outputs = [], []
    for i in range(m):
        logits = [beta*(masked[i][j]+context*sum(masked[k][j]/abs(k-i) for k in range(m) if k!=i)) if masked[i][j]>0 else -math.inf for j in range(n)] + [gamma]
        peak=max(logits)
        weights=[math.exp(v-peak) for v in logits]
        p=[v/sum(weights) for v in weights]
        probabilities.append(p)
        outputs.append(random.choices(dataset+[None],weights=p)[0])
    return probabilities, outputs, masked

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Multi-symbol probabilistic resolver')
        self.geometry('1050x720')
        self.configure(bg='#101820')
        self.dataset=DATA[:]; self.associations=[r[:] for r in A]
        self.running=False; self.job=None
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
            ttk.Scale(row,from_=0,to=maximum,variable=v,command=lambda x,l=label:l.configure(text=f'{float(x):.2f}')).pack(side='left',fill='x',expand=True)
        buttons=ttk.Frame(self); buttons.pack(fill='x',padx=16,pady=8)
        ttk.Button(buttons,text='Induce sequence',command=self.run_once).pack(side='left')
        self.toggle_button=ttk.Button(buttons,text='Start continuous',command=self.toggle); self.toggle_button.pack(side='left',padx=8)
        self.status=tk.StringVar(value='Built-in dataset'); ttk.Label(buttons,textvariable=self.status).pack(side='right')
        frame=ttk.Frame(self); frame.pack(fill='both',expand=True,padx=16)
        self.table=ttk.Treeview(frame,show='headings'); self.table.grid(row=0,column=0,sticky='nsew')
        for orient,axis in [('horizontal','x'),('vertical','y')]:
            sb=ttk.Scrollbar(frame,orient=orient,command=getattr(self.table,axis+'view')); self.table.configure(**{axis+'scrollcommand':sb.set}); sb.grid(row=1 if axis=='x' else 0,column=0 if axis=='x' else 1,sticky='ew' if axis=='x' else 'ns')
        frame.rowconfigure(0,weight=1); frame.columnconfigure(0,weight=1)
        self.table.tag_configure('null',foreground='#ff8d8d')
        self.output=tk.Text(self,height=6,bg='#081410',fg='#70f5a8',font=('Consolas',12),wrap='word'); self.output.pack(fill='x',padx=16,pady=12)
        self.run_once()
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
    def run_once(self):
        symbols=self.sequence.get().split(); source=getattr(self,'source_symbols',SYMBOLS)
        matrix=[self.associations[source.index(s)] if s in source else [0.0]*len(self.dataset) for s in symbols]
        p,out,mask=induce(symbols,self.dataset,matrix,*(v.get() for v in self.params))
        cols=['symbol']+[f'p{i}' for i in range(len(self.dataset))]+['null','output']
        self.table.delete(*self.table.get_children()); self.table.configure(columns=cols)
        for c,title in zip(cols,['Input']+self.dataset+['NULL','Retrieved']):
            self.table.heading(c,text=title); self.table.column(c,width=110,anchor='center',stretch=False)
        for s,row,o in zip(symbols,p,out): self.table.insert('', 'end',values=[s]+[f'{v:.1%}' for v in row]+[o if o is not None else 'NULL'],tags=('null',) if o is None else ())
        self.output.delete('1.0','end'); self.output.insert('end','INPUT:  '+' | '.join(symbols)+'\nOUTPUT: '+' | '.join(o if o is not None else '∅' for o in out))
        self.status.set(f'{len(symbols)} symbols / {sum(o is None for o in out)} unresolved / {len(self.dataset)} elements')
    def toggle(self):
        self.running=not self.running; self.toggle_button.configure(text='Stop continuous' if self.running else 'Start continuous')
        if self.running:self.tick()
        elif self.job is not None:self.after_cancel(self.job); self.job=None
    def tick(self):
        if self.running:self.run_once(); self.job=self.after(700,self.tick)

if __name__=='__main__': App().mainloop()
