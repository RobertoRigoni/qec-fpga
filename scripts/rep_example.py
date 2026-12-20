import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from model.codes import build_H, build_L_rep
from model.bp_float import decode
from model.bp_fixed import quantize_prior, decode_fixed
from model.sim import sample_errors


# --- Utility Functions ---
def make_tanner_graph(H: np.ndarray) :
    m, n = H.shape
    tg = nx.Graph()
    check_nodes = [("c", i) for i in range(m)]
    var_nodes = [("v", j) for j in range(n)]
    tg.add_nodes_from(check_nodes, bipartite=0, llr=None)
    tg.add_nodes_from(var_nodes, bipartite=1, s=None)

    r, c = np.where(H == 1)
    for pair in list(zip(r, c)) :
        tg.add_edge(check_nodes[pair[0]], var_nodes[pair[1]], m_vc=None, m_cv=None)

    return tg, check_nodes, var_nodes


# review this
def draw_tanner_graph(tg, check_nodes, var_nodes, e=None, s=None, path=None):
    """Draw a Tanner graph: variable nodes (circles) on top, checks (squares) below.
    Optionally color error qubits (e) and fired checks (s) red, and save to `path`."""
    n, m = len(var_nodes), len(check_nodes)

    # Positions: qubits on top row, checks centered underneath
    pos = {v: (j, 1) for j, v in enumerate(var_nodes)}
    offset = (n - m) / 2
    pos.update({c: (i + offset, 0) for i, c in enumerate(check_nodes)})

    var_colors = ["tab:red" if e is not None and e[j] else "lightgray" for j in range(n)]
    chk_colors = ["tab:red" if s is not None and s[i] else "lightgray" for i in range(m)]

    fig, ax = plt.subplots(figsize=(max(6, 0.9 * n), 3))
    nx.draw_networkx_edges(tg, pos, ax=ax, edge_color="gray")
    nx.draw_networkx_nodes(tg, pos, nodelist=var_nodes, node_shape="o",
                           node_color=var_colors, edgecolors="black", node_size=700, ax=ax)
    nx.draw_networkx_nodes(tg, pos, nodelist=check_nodes, node_shape="s",
                           node_color=chk_colors, edgecolors="black", node_size=650, ax=ax)
    nx.draw_networkx_labels(tg, pos, ax=ax, font_size=10)
    ax.set_axis_off()
    ax.margins(0.1)
    fig.tight_layout()

    if path:
        fig.savefig(path, dpi=150)
    plt.show()


# --- Test for 5-qubit example i.e. n=5 ---
# --- Small working examples to test bp_float.py's decode() and bp_fixed.py's decode_fixed()
if __name__ == "__main__" :
    rng = np.random.default_rng(seed=42) # 42 was the original seed, gives 0 1 0 0 1
    n = 5
    H = build_H(n)
    L = build_L_rep(n)
    p = 0.5
    #e = np.array(([0], [0], [1], [0], [0]), dtype=int)
    e = sample_errors(n=n, p=p, shots=1, rng=rng)[0]
    s = (H @ e) % 2
    #s = np.array(([1], [0], [0], [0]), dtype=int)

    print("Error Vector, e =", e)
    print("Syndrome Vector, s =", s)
    e_hat, converged, iter_num, posteriors = decode(H=H, s=s, p=0.01, max_iter=100)
    print("Float:", e_hat, converged, iter_num, posteriors)

    q = 4
    lam_q = quantize_prior(p=0.01, q=q, delta=np.log(0.99/0.01))

    e_hat_q, converged_q, iter_num_q, posteriors_q = decode_fixed(H=H, s=s, lam_q=lam_q, q=q, max_iter=100)

    print(f"Fixed (q={q}, lam_q={lam_q}):", e_hat_q, converged_q, iter_num_q, posteriors_q)
    print("Logical failure:", (not converged) or bool(((L @ (e + e_hat)) % 2).any()))

    #tg, check_nodes, var_nodes = make_tanner_graph(H)
    #draw_tanner_graph(tg, check_nodes, var_nodes, e=e, s=s, path="results/rep5_tanner2.png")
