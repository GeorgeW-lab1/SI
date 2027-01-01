"""Single-line display helpers shared by the CLI and GUI."""
def one_line(text):
    return " ".join(str(text).split())


def ranked_label(item,index,key="input"):
    return f"{index+1}. [{item['score']:.4f}] {one_line(item[key])}"


def ranked_line(items,key="input"):
    return " | ".join(ranked_label(item,i,key) for i,item in enumerate(items)) or "No matching predictions."
