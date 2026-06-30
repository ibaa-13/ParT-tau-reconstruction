import numpy as np
import matplotlib.pyplot as plt

def getFourMomentum(particle): #Returns the four momentum of a given particle
    momentum = particle.getMomentumVec()
    energy = particle.getEnergy()
    return [energy,momentum.X(),momentum.Y(),momentum.Z()]

def dotm(u,v):
    #Compute scalar product of two four vectors
    return u[0]*v[0] - np.dot(u[1:],v[1:])

def norm(u):
    return np.sqrt(dotm(u,u))

def compute_mask(features):
    mask = features[:, -1, :] > 0
    return mask.unsqueeze(dim=1)

def plotIntHist(x, x_label = '', y_label='',title=''):

    if isinstance(x, list) or isinstance(x, np.ndarray):
        l = np.array(x)
    else:
        print(f'Invalid type: {type(x)}')
        return

    bins = np.arange(l.min() - 0.5, l.max() + 1.5, 1)  # bin edges to center bins on integers

    plt.figure(figsize=(8,6))
    plt.hist(l, bins=bins, edgecolor='black', alpha=0.7)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.xticks(np.arange(l.min(), l.max() + 1, 1))  # integer ticks
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()
