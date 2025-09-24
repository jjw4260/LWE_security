# viz_patterns.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def pattern_dispersion_plot(features, title='pattern'):
    # features: (#samples, #dims), e.g., 16-d feature vectors from (A,b) samples
    cs = cosine_similarity(features)  # similarity matrix
    # use t-SNE on rows of cs or on features directly
    tsne = TSNE(n_components=3, perplexity=30, random_state=0)
    emb = tsne.fit_transform(features)
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(emb[:,0], emb[:,1], emb[:,2], s=8)
    ax.set_title(title)
    plt.show()