"""Shared vertically scrollable Tkinter text controls."""

def vertical_text(parent, **options):
    import tkinter as tk
    from tkinter import ttk

    container = ttk.Frame(parent)
    options.setdefault("wrap", "word")
    text = tk.Text(container, **options)
    bar = ttk.Scrollbar(container, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=bar.set)
    text.grid(row=0, column=0, sticky="nsew")
    bar.grid(row=0, column=1, sticky="ns")
    container.rowconfigure(0, weight=1)
    container.columnconfigure(0, weight=1)
    return container, text
