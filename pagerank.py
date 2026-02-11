import os
import random
import re
import sys
from collections import Counter

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])   
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(adjacency_matrix_T, idx_page, damping_factor,teleport_prob):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    nr_nodes = len(adjacency_matrix_T)
    distribution = {}
    for i in range(nr_nodes):
        prob_link = adjacency_matrix_T[i][idx_page] * damping_factor
        prob_random = (1 - damping_factor) * teleport_prob
        distribution[i] = prob_link + prob_random

    return distribution



def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """

    nodes = sorted(list(corpus.keys()))
    nr_nodes = len(nodes)
    teleport_prob = 1 / nr_nodes
    index = {nodo: i for i, nodo in enumerate(nodes)}


    # Adjacency Matrix
    adjacency_matrix = [[0 for _ in range(nr_nodes)] for _ in range(nr_nodes)]
    for source, destination in corpus.items():
        for dest in destination:
            r = index[source]
            c = index[dest]
            adjacency_matrix[r][c] = 1
    # Sum rows
    sum_col = [sum(riga) for riga in adjacency_matrix]
    #print(sum_col)

    # Transposing Matrix   
    adjacency_matrix_T = [list(riga) for riga in zip(*adjacency_matrix)]

    
    for i in range(nr_nodes):
        for j in range(nr_nodes):
            if sum_col[j] > 0:
                adjacency_matrix_T[i][j] /= sum_col[j]
            else:
                adjacency_matrix_T[i][j] = teleport_prob

    #print(adjacency_matrix_T)
    
    verif = [sum(col) for col in zip(*adjacency_matrix_T)]  

    #Initialize visited
    visited = dict.fromkeys(corpus, 0)
    #First page choice is picked at random:
    curr_page = random.choice(list(visited))
    visited[curr_page] += 1
    

    #print(visited)
    # For remaining n-1 samples, pick the page based on the transistion model:
    for _ in range(n-1): 
        idx_page = index[curr_page]
        model = transition_model(adjacency_matrix_T, idx_page, damping_factor,teleport_prob)    
 
        next_idx = random.choices(
            population=list(model.keys()),
            weights=list(model.values()),
            k=1
        )[0]
        
        
        curr_page = nodes[next_idx]
        visited[curr_page] += 1

    
    return {page: count / n for page, count in visited.items()}


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    threshold = 0.001


    nodes = sorted(list(corpus.keys()))
    nr_nodes = len(nodes)
    unif_vector_adj_matrix = 1 / nr_nodes
    index = {nodo: i for i, nodo in enumerate(nodes)}

    #1/n
    r_curr =  [unif_vector_adj_matrix for _ in range(nr_nodes)] 
    r_new =   [unif_vector_adj_matrix for _ in range(nr_nodes)] 

    #1-d*E
    teleport = (1.0 - damping_factor) / nr_nodes


    #print(r_curr)
    #print(unif_dist_vector)


    # Adjacency Matrix
    adjacency_matrix = [[0 for _ in range(nr_nodes)] for _ in range(nr_nodes)]
    for source, destination in corpus.items():
        for dest in destination:
            r = index[source]
            c = index[dest]
            adjacency_matrix[r][c] = 1
    # Sum rows
    sum_col = [sum(riga) for riga in adjacency_matrix]
    #print(sum_col)

    # Transposing Matrix   
    adjacency_matrix_T = [list(riga) for riga in zip(*adjacency_matrix)]
    
    for i in range(nr_nodes):
        for j in range(nr_nodes):
            if sum_col[j] > 0:
                adjacency_matrix_T[i][j] /= sum_col[j]
            else:
                adjacency_matrix_T[i][j] = unif_vector_adj_matrix

    #print(adjacency_matrix_T)
    
    verif = [sum(col) for col in zip(*adjacency_matrix_T)]  

    while True:
        r_new = [0 for _ in range(nr_nodes)]
        for i in range(nr_nodes):
            somma_link = 0
            for j in range(nr_nodes):
                somma_link += adjacency_matrix_T[i][j] * r_curr[j]
            
            # Applichiamo il damping factor e aggiungiamo il teletrasporto
            r_new[i] = (damping_factor * somma_link) + teleport

        # Verifica convergenza
        error = max(abs(r_new[i] - r_curr[i]) for i in range(nr_nodes))
        if error < threshold:
            r_curr = r_new # Ultimo aggiornamento prima di uscire
            break
        r_curr = list(r_new)

    return {nodes[i]: r_curr[i] for i in range(nr_nodes)}

if __name__ == "__main__":
    main()




"""
Python

import random

# 1. Inizio: scelgo una pagina a caso dal corpus
pagine_totali = list(corpus.keys())
pagina_attuale = random.choice(pagine_totali)

# Dizionario per i conteggi (quello che avevi inizializzato a 0)
conteggi = {p: 0 for p in pagine_totali}

# 2. Loop di campionamento (es. 10.000 passi)
for i in range(10000):
    # Aggiorno il conteggio della pagina dove mi trovo
    conteggi[pagina_attuale] += 1
    
    # Chiedo al transition model le probabilità per la pagina attuale
    probabilità = get_transition_model(corpus, pagina_attuale, damping_factor)
    
    # 3. Estraggo la PROSSIMA pagina basandomi sui pesi
    prossime_pagine = list(probabilità.keys())
    pesi = list(probabilità.values())
    
    # random.choices restituisce una lista, prendiamo l'elemento [0]
    pagina_attuale = random.choices(prossime_pagine, weights=pesi, k=1)[0]

# Alla fine, dividi i conteggi per il numero di campioni per avere il PageRank
pagerank = {p: c / 10000 for p, c in conteggi.items()}



"""