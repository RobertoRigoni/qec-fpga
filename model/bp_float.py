import numpy as np

# This decoder is equivalent to the golden model in bp_fixed.py, but it is floating-point
# rather than being the same arithmetic that the RTL computes 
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
        m_vc = m_vc.T # Using the transpose makes columns into rows, so it's easier to iterate through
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

        m_vc = m_vc.T # Transpose again to view original matrix
        converged = np.array_equal((H @ e_hat) % 2, s)
        iter_num += 1
        #break
        
    
    return e_hat, converged, iter_num, posteriors
    #return m_cv
    #return m_vc
