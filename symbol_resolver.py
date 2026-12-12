import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
import random
import csv


# ============================================================
# HARDCODED SYMBOLS AND ASSOCIATIONS
# ============================================================

SYMBOLS = ['A', 'B', 'C', 'D', 'E']

DATA = [
    'Memory',
    'Thought',
    'Perception',
    'Language',
    'Object'
]

A = [
    [0.95, 0.70, 0.35, 0.20, 0.10],
    [0.65, 0.95, 0.60, 0.45, 0.20],
    [0.35, 0.60, 0.95, 0.30, 0.75],
    [0.40, 0.75, 0.30, 0.95, 0.45],
    [0.20, 0.30, 0.75, 0.45, 0.95]
]


# ============================================================
# RANDOM SAMPLING
# ============================================================

def make_draws(m, n):
    return (
        [
            [random.random() for _ in range(n)]
            for _ in range(m)
        ],
        [random.random() for _ in range(m)]
    )


# ============================================================
# PROBABILISTIC RESOLVER
# ============================================================

def induce(
    symbols,
    dataset,
    associations,
    alpha,
    beta,
    gamma,
    context,
    draws=None
):
    m = len(symbols)
    n = len(dataset)

    if draws is None:
        draws = make_draws(m, n)

    edges, samples = draws

    # Disconnect associations according to alpha.
    masked = [
        [
            value if edges[i][j] >= alpha else 0.0
            for j, value in enumerate(row)
        ]
        for i, row in enumerate(associations)
    ]

    probabilities = []
    outputs = []

    for i in range(m):

        logits = []

        for j in range(n):

            if masked[i][j] <= 0:
                logits.append(-math.inf)
                continue

            # Distance-weighted contextual contribution.
            contextual_sum = sum(
                masked[k][j] / abs(k - i)
                for k in range(m)
                if k != i
            )

            association = (
                masked[i][j]
                + context * contextual_sum
            )

            logits.append(beta * association)

        # NULL remains an independent outcome.
        logits.append(gamma)

        # Numerically stable softmax.
        peak = max(logits)

        weights = [
            math.exp(value - peak)
            for value in logits
        ]

        total = sum(weights)

        p = [
            value / total
            for value in weights
        ]

        probabilities.append(p)

        # Inverse cumulative probability sampling.
        u = samples[i]
        selected = n

        for j, probability in enumerate(p):
            u -= probability

            if u < 0:
                selected = j
                break

        if selected == n:
            outputs.append(None)
        else:
            outputs.append(dataset[selected])

    return probabilities, outputs, masked


# ============================================================
# ENTROPY AND INFORMATION METRICS
# ============================================================

def entropy(probabilities):
    return -sum(
        p * math.log2(p)
        for p in probabilities
        if p > 0
    )


def normalized_entropy(probabilities):
    if len(probabilities) <= 1:
        return 0.0

    return (
        entropy(probabilities)
        / math.log2(len(probabilities))
    )


# ============================================================
# GUI
# ============================================================

class App(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title(
            'Multi-symbol probabilistic resolver'
        )

        self.geometry('1200x850')
        self.minsize(850, 650)

        self.configure(bg='#101820')

        self.source_symbols = SYMBOLS[:]
        self.dataset = DATA[:]

        self.associations = [
            row[:] for row in A
        ]

        self.draws = None
        self.draw_key = None
        self.refresh_job = None

        self.params = []

        self.live_resampling = tk.BooleanVar(
            value=True
        )

        self.sequence = tk.StringVar(
            value='A B C D E'
        )

        self.status = tk.StringVar(
            value='Built-in dataset'
        )

        self.metrics = tk.StringVar(
            value=''
        )

        self.build_style()
        self.build_ui()

        self.sequence.trace_add(
            'write',
            self.sequence_changed
        )

        self.run_once(resample=True)

    # ========================================================
    # STYLE
    # ========================================================

    def build_style(self):

        style = ttk.Style(self)
        style.theme_use('clam')

        style.configure(
            '.',
            background='#101820',
            foreground='#d9f5e5',
            fieldbackground='#20312f',
            font=('Consolas', 10)
        )

        style.configure(
            'TButton',
            background='#25463c',
            foreground='#d9f5e5',
            padding=6
        )

        style.map(
            'TButton',
            background=[
                ('active', '#386c55')
            ]
        )

        style.configure(
            'TEntry',
            fieldbackground='#20312f',
            foreground='#d9f5e5'
        )

        style.configure(
            'Treeview',
            background='#172724',
            fieldbackground='#172724',
            foreground='#d9f5e5',
            rowheight=30
        )

        style.configure(
            'Treeview.Heading',
            background='#25463c',
            foreground='white'
        )

        style.configure(
            'Horizontal.TScale',
            background='#101820',
            troughcolor='#20312f'
        )

    # ========================================================
    # BUILD INTERFACE
    # ========================================================

    def build_ui(self):

        ttk.Label(
            self,
            text='MULTI-SYMBOL // ASSOCIATIVE RESOLVER',
            font=('Consolas', 20, 'bold')
        ).pack(pady=14)

        # ----------------------------------------------------
        # SYMBOL INPUT
        # ----------------------------------------------------

        bar = ttk.Frame(self)
        bar.pack(fill='x', padx=16, pady=6)

        ttk.Label(
            bar,
            text='Symbol sequence:'
        ).pack(side='left')

        ttk.Entry(
            bar,
            textvariable=self.sequence,
            width=35
        ).pack(side='left', padx=8)

        ttk.Button(
            bar,
            text='Load CSV',
            command=self.load
        ).pack(side='right', padx=4)

        ttk.Button(
            bar,
            text='Reset dataset',
            command=self.reset_dataset
        ).pack(side='right', padx=4)

        # ----------------------------------------------------
        # SLIDERS
        # ----------------------------------------------------

        controls = ttk.Frame(self)

        controls.pack(
            fill='x',
            padx=16,
            pady=12
        )

        slider_settings = [
            ('Disconnection', 0.25, 1.0),
            ('Precision', 3.0, 10.0),
            ('Null bias', 0.5, 10.0),
            ('Context', 0.1, 1.0)
        ]

        for name, initial, maximum in slider_settings:

            variable = tk.DoubleVar(
                value=initial
            )

            self.params.append(variable)

            row = ttk.Frame(controls)
            row.pack(fill='x', pady=5)

            ttk.Label(
                row,
                text=name,
                width=18
            ).pack(side='left')

            value_label = ttk.Label(
                row,
                text=f'{initial:.2f}',
                width=8
            )

            value_label.pack(side='right')

            ttk.Scale(
                row,
                from_=0,
                to=maximum,
                variable=variable,
                command=lambda value, label=value_label:
                    self.slider_changed(value, label)
            ).pack(
                side='left',
                fill='x',
                expand=True,
                padx=8
            )

        # ----------------------------------------------------
        # BUTTONS
        # ----------------------------------------------------

        buttons = ttk.Frame(self)

        buttons.pack(
            fill='x',
            padx=16,
            pady=8
        )

        ttk.Button(
            buttons,
            text='Resample',
            command=lambda: self.run_once(
                resample=True
            )
        ).pack(side='left', padx=4)

        ttk.Checkbutton(
            buttons,
            text='Live resampling',
            variable=self.live_resampling,
            command=self.refresh
        ).pack(side='left', padx=12)

        ttk.Label(
            buttons,
            textvariable=self.status
        ).pack(side='right')

        # ----------------------------------------------------
        # PROBABILITY TABLE
        # ----------------------------------------------------

        ttk.Label(
            self,
            text='PROBABILITY DISTRIBUTION',
            font=('Consolas', 12, 'bold')
        ).pack(pady=6)

        frame = ttk.Frame(self)

        frame.pack(
            fill='both',
            expand=True,
            padx=16
        )

        self.table = ttk.Treeview(
            frame,
            show='headings'
        )

        self.table.grid(
            row=0,
            column=0,
            sticky='nsew'
        )

        x_scroll = ttk.Scrollbar(
            frame,
            orient='horizontal',
            command=self.table.xview
        )

        y_scroll = ttk.Scrollbar(
            frame,
            orient='vertical',
            command=self.table.yview
        )

        self.table.configure(
            xscrollcommand=x_scroll.set,
            yscrollcommand=y_scroll.set
        )

        x_scroll.grid(
            row=1,
            column=0,
            sticky='ew'
        )

        y_scroll.grid(
            row=0,
            column=1,
            sticky='ns'
        )

        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self.table.tag_configure(
            'null',
            foreground='#ff8d8d'
        )

        self.table.tag_configure(
            'resolved',
            foreground='#70f5a8'
        )

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        ttk.Label(
            self,
            textvariable=self.metrics,
            font=('Consolas', 11)
        ).pack(
            fill='x',
            padx=16,
            pady=10
        )

        # ----------------------------------------------------
        # OUTPUT
        # ----------------------------------------------------

        self.output = tk.Text(
            self,
            height=10,
            bg='#081410',
            fg='#70f5a8',
            insertbackground='#70f5a8',
            font=('Consolas', 11),
            wrap='word'
        )

        self.output.pack(
            fill='x',
            padx=16,
            pady=12
        )

    # ========================================================
    # LIVE UPDATES
    # ========================================================

    def sequence_changed(self, *args):
        self.schedule_refresh()

    def slider_changed(self, value, label):

        label.configure(
            text=f'{float(value):.2f}'
        )

        self.schedule_refresh()

    def schedule_refresh(self):

        if self.refresh_job is not None:
            self.after_cancel(
                self.refresh_job
            )

        self.refresh_job = self.after(
            20,
            self.refresh
        )

    def refresh(self):

        if self.refresh_job is not None:
            self.after_cancel(
                self.refresh_job
            )

        self.refresh_job = None

        # FIX:
        # Slider movement can now regenerate random
        # masks and samples for hardcoded symbols.

        self.run_once(
            resample=self.live_resampling.get()
        )

    # ========================================================
    # RESET BUILT-IN DATASET
    # ========================================================

    def reset_dataset(self):

        self.source_symbols = SYMBOLS[:]
        self.dataset = DATA[:]

        self.associations = [
            row[:] for row in A
        ]

        self.draws = None
        self.draw_key = None

        self.sequence.set(
            ' '.join(SYMBOLS)
        )

        self.run_once(resample=True)

    # ========================================================
    # CSV LOADING
    # ========================================================

    def load(self):

        path = filedialog.askopenfilename(
            filetypes=[
                ('CSV files', '*.csv'),
                ('All files', '*.*')
            ]
        )

        if not path:
            return

        try:

            with open(
                path,
                encoding='utf-8-sig',
                newline=''
            ) as f:

                reader = csv.DictReader(f)

                required = {
                    'symbol',
                    'element',
                    'weight'
                }

                if not required.issubset(
                    reader.fieldnames or []
                ):
                    raise ValueError(
                        'CSV requires symbol,element,weight'
                    )

                rows = list(reader)

            if not rows:
                raise ValueError('Empty CSV dataset')

            symbols = list(dict.fromkeys(
                row['symbol'].strip()
                for row in rows
            ))

            data = list(dict.fromkeys(
                row['element'].strip()
                for row in rows
            ))

            if not all(symbols + data):
                raise ValueError(
                    'Empty symbol or element'
                )

            symbol_index = {
                s: i for i, s in enumerate(symbols)
            }

            element_index = {
                e: j for j, e in enumerate(data)
            }

            matrix = [
                [0.0] * len(data)
                for _ in symbols
            ]

            for row in rows:

                weight = float(row['weight'])

                if (
                    not math.isfinite(weight)
                    or not 0 <= weight <= 1
                ):
                    raise ValueError(
                        'Weights must be between 0 and 1'
                    )

                i = symbol_index[
                    row['symbol'].strip()
                ]

                j = element_index[
                    row['element'].strip()
                ]

                matrix[i][j] = weight

            self.source_symbols = symbols
            self.dataset = data
            self.associations = matrix

            self.draws = None
            self.draw_key = None

            self.sequence.set(
                ' '.join(symbols)
            )

            self.run_once(resample=True)

        except Exception as e:

            messagebox.showerror(
                'Dataset error',
                str(e)
            )

    # ========================================================
    # EXECUTE RESOLVER
    # ========================================================

    def run_once(self, resample=True):

        symbols = self.sequence.get().split()

        source_index = {
            s: i
            for i, s in enumerate(
                self.source_symbols
            )
        }

        matrix = [
            self.associations[source_index[s]][:]
            if s in source_index
            else [0.0] * len(self.dataset)
            for s in symbols
        ]

        key = (
            tuple(symbols),
            tuple(self.dataset),
            tuple(tuple(row) for row in matrix)
        )

        # Generate new samples when requested or when
        # the symbol sequence or dataset has changed.

        if (
            resample
            or self.draws is None
            or key != self.draw_key
        ):

            self.draws = make_draws(
                len(symbols),
                len(self.dataset)
            )

            self.draw_key = key

        alpha, beta, gamma, context = [
            variable.get()
            for variable in self.params
        ]

        p, out, mask = induce(
            symbols,
            self.dataset,
            matrix,
            alpha,
            beta,
            gamma,
            context,
            draws=self.draws
        )

        self.update_table(
            symbols,
            p,
            out
        )

        self.update_output(
            symbols,
            p,
            out,
            mask
        )

    # ========================================================
    # UPDATE TABLE
    # ========================================================

    def update_table(
        self,
        symbols,
        probabilities,
        outputs
    ):

        columns = (
            ['symbol']
            + [
                f'p{i}'
                for i in range(len(self.dataset))
            ]
            + ['null', 'entropy', 'output']
        )

        headings = (
            ['Input']
            + self.dataset
            + ['NULL', 'Entropy', 'Retrieved']
        )

        self.table.delete(
            *self.table.get_children()
        )

        self.table.configure(
            columns=columns
        )

        for column, heading in zip(
            columns,
            headings
        ):

            self.table.heading(
                column,
                text=heading
            )

            self.table.column(
                column,
                width=115,
                anchor='center',
                stretch=False
            )

        for symbol, row, output in zip(
            symbols,
            probabilities,
            outputs
        ):

            values = (
                [symbol]
                + [f'{v:.1%}' for v in row]
                + [f'{entropy(row):.3f}']
                + [
                    output
                    if output is not None
                    else 'NULL'
                ]
            )

            self.table.insert(
                '',
                'end',
                values=values,
                tags=(
                    'null'
                    if output is None
                    else 'resolved',
                )
            )

    # ========================================================
    # UPDATE OUTPUT AND DIAGNOSTICS
    # ========================================================

    def update_output(
        self,
        symbols,
        probabilities,
        outputs,
        mask
    ):

        count = len(symbols)

        unresolved = sum(
            output is None
            for output in outputs
        )

        resolved = count - unresolved

        resolution_rate = (
            resolved / count
            if count else 0.0
        )

        mean_entropy = (
            sum(
                entropy(row)
                for row in probabilities
            ) / count
            if count else 0.0
        )

        mean_null = (
            sum(
                row[-1]
                for row in probabilities
            ) / count
            if count else 0.0
        )

        mean_uncertainty = (
            sum(
                normalized_entropy(row)
                for row in probabilities
            ) / count
            if count else 0.0
        )

        total_edges = (
            count * len(self.dataset)
        )

        active_edges = sum(
            value > 0
            for row in mask
            for value in row
        )

        connectivity = (
            active_edges / total_edges
            if total_edges else 0.0
        )

        self.status.set(
            f'{count} symbols / '
            f'{unresolved} unresolved / '
            f'{len(self.dataset)} elements'
        )

        self.metrics.set(
            f'Connectivity: {connectivity:.1%}   |   '
            f'Resolution: {resolution_rate:.1%}   |   '
            f'Entropy: {mean_entropy:.3f} bits   |   '
            f'NULL: {mean_null:.1%}'
        )

        input_text = ' | '.join(symbols)

        output_text = ' | '.join(
            output
            if output is not None
            else '∅'
            for output in outputs
        )

        alpha, beta, gamma, context = [
            variable.get()
            for variable in self.params
        ]

        text = (
            f'INPUT:  {input_text}\n'
            f'OUTPUT: {output_text}\n\n'

            f'Disconnection : {alpha:.3f}\n'
            f'Precision     : {beta:.3f}\n'
            f'Null bias     : {gamma:.3f}\n'
            f'Context       : {context:.3f}\n'

            f'Active edges  : '
            f'{active_edges}/{total_edges}\n'

            f'Uncertainty   : '
            f'{mean_uncertainty:.2%}\n'

            f'Sampling mode : '
            f'{"LIVE" if self.live_resampling.get() else "FIXED"}'
        )

        self.output.delete('1.0', 'end')
        self.output.insert('end', text)


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    App().mainloop()
