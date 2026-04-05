import numpy as np
def compute_pagerank(nodes, edges, d=0.85, max_iter=100, tol=1e-6):
    n = len(nodes)
    index = {node: i for i, node in enumerate(nodes)}
    M = np.zeros((n, n))
    for src, dst in edges:
        i = index[src]
        j = index[dst]
        M[j][i] += 1
    for i in range(n):
        if M[:, i].sum() != 0:
            M[:, i] /= M[:, i].sum()
        else:
            M[:, i] = 1.0 / n
    A = np.eye(n) - d * M
    B = np.ones(n) * (1 - d) / n
    X = np.zeros(n)
    for _ in range(max_iter):
        X_new = np.copy(X)
        for i in range(n):
            sum1 = np.dot(A[i, :i], X_new[:i])
            sum2 = np.dot(A[i, i+1:], X[i+1:])
            X_new[i] = (B[i] - sum1 - sum2) / A[i, i]
        if np.linalg.norm(X_new - X) < tol:
            break
        X = X_new
    return {nodes[i]: float(X[i]) for i in range(n)}