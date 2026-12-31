"""Target-centred relational geometry for observed lexical use cases.

The coordinate system is linguistic, not physical: signed token displacement
from the masked word, crossed with categorical/functional feature channels.
"""
from dataclasses import dataclass
from itertools import combinations
from math import sqrt

FUNCTIONS = {
    "modal": "can could may might must shall should will would",
    "determiner": "the a an this that these those each every some any",
    "pronoun": "i you he she it we they me him her us them",
    "copula": "am is are was were be been being",
    "negation": "not never no",
    "infinitive": "to",
    "conjunction": "and or but nor yet",
    "preposition": "in on at by from with into over under through near during",
    "degree": "very quite rather extremely too",
}
FUNCTION_ROLE = {word: f"function:{role}" for role, words in FUNCTIONS.items() for word in words.split()}

@dataclass(frozen=True)
class Node:
    x: int
    token: str
    roles: frozenset

    @property
    def weight(self):
        return 1 / sqrt(abs(self.x)) if self.x else 0.0

@dataclass(frozen=True)
class SpatialStructure:
    nodes: tuple
    radius: int

    def keys(self):
        """Broad retrieval keys; final comparison uses ordered geometry."""
        result = set()
        for node in self.nodes:
            side = "L" if node.x < 0 else "R"
            result.add(f"spatial:token:{side}:{node.token}")
            for role in node.roles:
                result.add(f"spatial:role:{side}:{role}")
        return result

    def record(self):
        nodes = [{"x": n.x, "token": n.token, "roles": sorted(n.roles)} for n in self.nodes]
        nodes.append({"x": 0, "token": "[TARGET]", "roles": []})
        nodes.sort(key=lambda n: n["x"])
        # Incidence grid: rows are signed positions, columns are observed channels.
        channels = sorted({r for n in self.nodes for r in n.roles})
        grid = [[int(c in n["roles"]) for c in channels] for n in nodes]
        edges = [{"from": a["x"], "to": b["x"], "displacement": b["x"]-a["x"]}
                 for a,b in zip(nodes, nodes[1:])]
        return {"coordinate_system": "signed_token_offset", "radius": self.radius,
                "nodes": nodes, "ordered_edges": edges,
                "property_channels": channels, "incidence_matrix": grid}


def spatial_structure(tokens, i, dictionary, canonical, radius=4):
    nodes = []
    for j in range(max(0, i-radius), min(len(tokens), i+radius+1)):
        if j == i or tokens[j] == tokens[i]:
            continue
        token = tokens[j]
        roles = {canonical(d) for d in dictionary.get(token, ())}
        # Closed-class words define structural landmarks; noisy dictionary
        # noun/adjective labels for these words are not useful geometry.
        if token in FUNCTION_ROLE:
            roles = {FUNCTION_ROLE[token]}
        nodes.append(Node(j-i, token, frozenset(roles)))
    return SpatialStructure(tuple(nodes), radius)


def node_similarity(a, b):
    if a.token == b.token:
        return 1.0
    common = a.roles & b.roles
    if not common:
        return 0.0
    return 0.70 + 0.20 * len(common) / len(a.roles | b.roles)


def ordered_alignment(a, b):
    """Maximum-weight non-crossing alignment with skipped nodes allowed.

    A node cannot cross the target and cannot be reused in an alignment.
    Relative offset displacement is penalised; lexical substitution with
    compatible roles is allowed.
    """
    m,n = len(a),len(b)
    dp = [[0.0]*(n+1) for _ in range(m+1)]
    trace = [[None]*(n+1) for _ in range(m+1)]
    for i in range(1,m+1):
        for j in range(1,n+1):
            best = dp[i-1][j]
            choice = "up"
            if dp[i][j-1] > best:
                best,choice = dp[i][j-1],"left"
            x,y = a[i-1],b[j-1]
            sim = node_similarity(x,y)
            weight = min(x.weight,y.weight) * sim / (1+0.45*abs(x.x-y.x))
            if x.x*y.x > 0 and weight > 0 and dp[i-1][j-1]+weight > best:
                best,choice = dp[i-1][j-1]+weight,"match"
            dp[i][j],trace[i][j] = best,choice
    pairs = []
    i,j=m,n
    while i and j:
        choice = trace[i][j]
        if choice=="match":
            x,y = a[i-1],b[j-1]
            sim = node_similarity(x,y)
            pairs.append((x,y,sim))
            i-=1; j-=1
        elif choice=="up":
            i-=1
        else:
            j-=1
    return dp[m][n],list(reversed(pairs))


def compare_geometry(a, b):
    score,pairs = ordered_alignment(a.nodes,b.nodes)
    denom = max(sum(n.weight for n in a.nodes),sum(n.weight for n in b.nodes))
    coverage = score/denom if denom else 0.0
    # Include the central anchor in pairwise edge displacement comparisons.
    coordinates = [(0,0)] + [(x.x,y.x) for x,y,_ in pairs]
    distortions = [abs((p[0]-q[0])-(p[1]-q[1])) for p,q in combinations(coordinates,2)]
    relation = sum(1/(1+d) for d in distortions)/len(distortions) if distortions else 0.0
    similarity = coverage*(0.75+0.25*relation)
    return {
        "spatial_similarity": similarity, "node_coverage": coverage,
        "relation_preservation": relation, "matched_nodes": len(pairs),
        "alignment": [{"target_x": x.x, "reference_x": y.x,
                       "target_token": x.token, "reference_token": y.token,
                       "shared_roles": sorted(x.roles & y.roles), "node_similarity": round(sim,6),
                       "displacement_error": abs(x.x-y.x)} for x,y,sim in pairs],
        "unmatched_target_positions": sorted(set(n.x for n in a.nodes)-{x.x for x,_,_ in pairs}),
        "unmatched_reference_positions": sorted(set(n.x for n in b.nodes)-{y.x for _,y,_ in pairs}),
    }


def deduce_properties(matches, comparisons, methods):
    """Return relational properties shared by category-aligned witnesses.

    A property is expressed in the query's coordinate system; properties that
    survive every exclusive supporting use case are distinguished from those
    supported by only some cases.
    """
    result = {}
    for category, method in methods.items():
        if method != "spatial_deduction":
            continue
        witnesses = set(comparisons[category]["exclusive_support"])
        per_case = {}
        for case in matches:
            word = case["reference_word"]
            if word not in witnesses:
                continue
            properties = set()
            alignment = case["geometry"]["alignment"]
            coords = [(0,0)]
            for pair in alignment:
                x,y = pair["target_x"],pair["reference_x"]
                coords.append((x,y))
                for role in pair["shared_roles"]:
                    properties.add(f"offset:{x:+d}|role:{role}")
                if pair["target_token"] == pair["reference_token"]:
                    properties.add(f"offset:{x:+d}|token:{pair['target_token']}")
                if x == y:
                    properties.add(f"preserved_offset:{x:+d}")
            for (xa,ya),(xb,yb) in combinations(sorted(coords),2):
                if xb-xa == yb-ya:
                    properties.add(f"preserved_edge:{xa:+d}->{xb:+d}|distance:{xb-xa}")
            per_case[word]=properties
        if per_case:
            rows=list(per_case.values())
            union=set.union(*rows)
            intersection=set.intersection(*rows)
            result[category] = {
                "witnesses": sorted(per_case),
                "property_intersection": sorted(intersection),
                "property_union": sorted(union),
                "property_difference": sorted(union-intersection),
                "witness_properties": {w:sorted(ps) for w,ps in per_case.items()},
            }
    return result
