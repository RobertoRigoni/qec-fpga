import numpy as np
import scipy
import matplotlib.pyplot as plt
import networkx as nx

# Test: for n=5, should print the matrix from the example: 1's on diagonal, with another 1 to the right on each row
def build_H(n: int) :
    H = np.eye(n-1, n, dtype=int)
    for i in range(n-1) :
        H[i, i + 1] = 1
    assert all((H[i, i] == 1) and (H[i, i+1] == 1) and (H.shape == (n-1, n)) for i in range(n-1)), "Example H is not built correctly"

    return H

# --- Setup Functions ---
def sample_errors(H: np.ndarray, p: float) :
    rng = np.random.default_rng(seed=42) # 42 was the original seed, gives 0 1 0 0 1

    assert p >= 0 and p <= 1, "p is not a valid probability. Enter a number between 0 and 1, inclusive."
    return (rng.random(size=H.shape[1]) < p).astype(int).T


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


def decode(H: np.ndarray, s: np.ndarray, p: float, max_iter: int) :
    m, n = H.shape
    row, col = np.where(H == 1)
    msg_coords = list(zip(row, col))
    #msg_coords_index = 0
    s = s.ravel()
    
    lam = np.log((1-p)/p)
    #deltas = np.zeros(len(msg_coords))
    m_cv = np.zeros((m, n), dtype=float)
    m_vc = np.where(H == 1, lam, 0).astype(float)
    posteriors = np.zeros(n)
    e_hat = np.zeros(n, dtype=int)
    converged  = False
    
    iter_num = 0
    while iter_num < max_iter and not converged:
        for c, check in enumerate(m_cv) :
            for v, msg_cv in enumerate(check) :
                if H[c, v] == 0 :
                    pass
                else :
                    vs = np.flatnonzero(H[c])
                    v_primes = vs[vs != v]
                    #v_primes = v_primes[v_primes != 0]
                    #sgns = [v_primes[i]/v_primes[i] for i in range(len(v_primes))]
                    current_v_vals = m_vc[c, v_primes]
                    #sgns = [m_vc[c][i]/m_vc[c][i] for i in v_primes]
                    sgn = (-1)**(s[c] + np.count_nonzero(current_v_vals < 0))
                    m_cv[c, v] = sgn*(np.min(np.abs(current_v_vals)))
        
        #break
        m_vc = m_vc.T
        for v, qubit in enumerate(m_vc) :
            for c, msg_vc in enumerate(qubit) :
                if H[c, v] == 0 :
                    pass
                else : 
                    cs = np.flatnonzero((H.T)[v])
                    c_primes = cs[cs != c]
                    #c_primes = np.delete(qubit, c)
                    current_c_vals = [(m_cv.T)[v][i] for i in c_primes]
                    m_vc[v, c] = lam + np.sum(current_c_vals)
            posteriors[v] = lam + np.sum((m_cv.T)[v])
            if posteriors[v] < 0 :
                e_hat[v] = 1
            else :
                e_hat[v] = 0

        m_vc = m_vc.T
        converged = np.array_equal((H @ e_hat) % 2, s)
        iter_num += 1
        #break
        
    
    return e_hat, converged, iter_num, posteriors
    #return m_cv
    #return m_vc


# --- Testing ---
def test_decoder(H: np.ndarray, e: np.ndarray, p: float, max_iter: int) :
    return None

H = build_H(5)
p = 0.5
#e = np.array(([0], [0], [1], [0], [0]), dtype=int)
e = sample_errors(H=H, p=p)
s = (H @ e) % 2
#s = np.array(([1], [0], [0], [0]), dtype=int)

print("Syndrome Vector, s =", s)
print(decode(H=H, s=s, p=0.01, max_iter=100))
print(sample_errors(H=H, p=0.5))

#tg, check_nodes, var_nodes = make_tanner_graph(H)
#draw_tanner_graph(tg, check_nodes, var_nodes, e=e, s=s, path="results/rep5_tanner2.png")
