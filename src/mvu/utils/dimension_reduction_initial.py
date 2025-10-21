#!/usr/bin/env python
# coding: utf-8

import cvxpy as cvx
import numpy as np
from sklearn.datasets import make_swiss_roll
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform

# Generate data

# number of samples
n = 100

# noise
noise_level = 0

# data
X, t = make_swiss_roll(n_samples=n, noise=noise_level, random_state=1)

print(X.shape)

# Plot the manifold
# get_ipython().run_line_magic('matplotlib', 'inline')

fig = plt.figure(figsize=(14, 7))
ax = fig.add_subplot(121, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap=plt.cm.Spectral)
ax.axis('off')
ax = fig.add_subplot(122)
ax.scatter(X[:, 0], X[:, 2], c=t, cmap=plt.cm.Spectral)
ax.axis('off')
#plt.savefig('swiss_roll_dataset.png', dpi=300)
plt.show()

# Compute pairwise distances
D = squareform(pdist(X))
# squared distances
sD = D**2

print(D.shape)

# Parameter of the procedure
eps = 1
C = 2/np.pi
#C = np.minimum(2/np.pi, eps/np.max(D))
print('C =', C)

# variables
K = cvx.Variable((n, n), symmetric=True)
t = cvx.Variable(1)

# objective
obj = cvx.Minimize(t)

# constraints
constraints = [K >> 0]

for i in range(n):
    for j in range(i+1, n):
        constraints += [K[i, i] + K[j, j] - 2*K[i, j] >= C**2 * sD[i, j]]
        if (D[i, j] < eps):
            constraints += [K[i, i] + K[j, j] - 2 *
                            K[i, j] - sD[i, j] <= t * sD[i, j]]
            constraints += [K[i, i] + K[j, j] - 2 *
                            K[i, j] - sD[i, j] >= -t * sD[i, j]]

print('Total number of constraints:', len(constraints))

prob = cvx.Problem(obj, constraints)

result = prob.solve()

# matrix of pairwise distances
K_opt = np.array(K.value)

# recover the vectors
u, sigma, v = np.linalg.svd(K_opt, full_matrices=False)

print(sigma)

# Recover embedding
d = 3

Y = u[:, :d] @ np.diag(sigma[:d]**0.5)

# Plot the manifold
# get_ipython().run_line_magic('matplotlib', 'inline')

if (d == 3):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(Y[:, 0], Y[:, 1], Y[:, 2], 'ro')
    ax.axis('off')
    #plt.savefig('swiss_roll_recovered.png', dpi=300)
    plt.show()
elif (d == 2):
    fig = plt.figure(figsize=(7, 7))
    plt.plot(Y[:, 0], Y[:, 1], 'ro')
    ax.axis('off')
    #plt.savefig('swiss_roll_recovered.png', dpi=300)
    plt.show()
