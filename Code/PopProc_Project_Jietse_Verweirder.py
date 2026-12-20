import argparse
import random
from scipy.optimize import fsolve
import sympy as sym
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import statistics as st


def arg_parse():
    """
    Parses the arguments given in the command line
    The help argument describes the function of each command
    """
    parser = argparse.ArgumentParser(description='Add description here')
    parser.add_argument('-pop', help='"Random": make a random initial population|"popfile": give the file of the initial population')
    parser.add_argument('-pop_size', type=int, default=100, help='Size of your population, number of individuals')
    parser.add_argument('-pm', type=float, default=0.1, help='The mutation rate, given as a float')
    parser.add_argument('-alpha', type=float, default=0.5, help='The crossover rate, given as a float')
    parser.add_argument('-npic', type=int, help='The number of generations passed before a visual representations is made')
    parser.add_argument('-stdev', type=float, help='The cut-off value for the stddev of your fitness values')

    return parser.parse_args()


def make_random_init_pop(pop_size, genome_size, interval):
    """
    Makes initial population based on parameters given in the command line
    Generates a population of size pop_size
    Generates individuals of size genome_size
    If interval is None, it generates random float numbers
    If interval is given, it generates random float numbers in that interval
    """
    pop = []
    for _ in range(pop_size):   # making a population with size pop_size
        genome = []
        for _ in range(genome_size):  # making individuals of size genome_size
            # generate random float numbers within the interval
            gene = random.uniform(interval[0], interval[1])
            genome.append(gene)
        pop.append(genome)

    return pop


def init_pop(popfile):
    """
    Reads in an already existing population
    Format of the file same as writen out in visual_repr
    """
    population = []
    with open(popfile, 'r') as f:
        for line in f:
            line = line.rstrip()
            ind = [float(x) for x in line.split('\t')]
            population.append(ind)

    return population


def fitness(population):
    """
    Calculates the fitness of each individual based on Himmelblau's function
    Appends the fitness to the corresponding individual
    """
    population_fitness = []
    for ind in population:
        x = ind[0]
        y = ind[1]
        a = x**2 + y - 11
        b = x + y**2 - 7
        c = a**2 + b**2
        f = 0 - c
        population_fitness.append([[ind[0], ind[1]], f])

    return population_fitness


def visual_repr(population, iteration, repetition, arguments, stddev, sol=False):
    """
    Makes the visual representation of the individuals
    The individuals are plotted on the contourplot of the Himmelblau function
    """
    # population to dataframe
    df = pd.DataFrame(population, columns=['x', 'y'])

    # arrange the grid of the contour plot
    delta = 0.025
    x = np.arange(-5.0, 5.0, delta)
    y = np.arange(-5.0, 5.0, delta)
    X, Y = np.meshgrid(x, y)
    Z = (X**2 + Y - 11)**2 + (X + Y**2 - 7)**2

    # colors of the contours
    color1 = ['darkblue' for _ in range(5)]
    color2 = ['blue' for _ in range(5)]
    color3 = ['lightblue' for _ in range(5)]
    color4 = ['green' for _ in range(5)]
    color5 = ['yellow' for _ in range(5)]
    color6 = ['orange' for _ in range(5)]
    color7 = ['red' for _ in range(5)]
    color8 = ['brown' for _ in range(5)]

    color = []
    for c in color1:
        color.append(c)
    for c in color2:
        color.append(c)
    for c in color3:
        color.append(c)
    for c in color4:
        color.append(c)
    for c in color5:
        color.append(c)
    for c in color6:
        color.append(c)
    for c in color7:
        color.append(c)
    for c in color8:
        color.append(c)

    fig, ax = plt.subplots()

    # the contour plot with the color scheme
    # zorder gives the relative order in which it appears (under scatter plot)
    CS = ax.contour(X, Y, Z, levels=np.arange(0, 200, 5), colors=color, zorder=-1)

    # color bar on the right of the figure
    fig.colorbar(CS, shrink=0.9)

    # arrange the title of the figure
    run = f'{repetition}|gen={iteration}|pop_size={arguments.pop_size}|mut_rate={arguments.pm * 100}%|alpha={arguments.alpha}\ncutoff_stddev={arguments.stdev}|current_stddev={round(stddev, 6)}'
    print(f'{run}\n')
    ax.set_title(run)

    # scatter plot of the individuals as x
    # zorder is here bigger than contour plot, so scatter lays above contour
    plt.scatter(df['x'], df['y'], s=20, c='black', marker='x', zorder=1)

    # making the output folders
    if not os.path.isdir('Output'):
        os.mkdir('Output')
    if not os.path.isdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}'):
        os.mkdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}')
    if not os.path.isdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/{repetition}'):
        os.mkdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/{repetition}')

    # save the figure to the designated folder
    plt.savefig(fname=f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/{repetition}/{repetition}Gen{iteration}.pdf')
    plt.close()

    # write the initial population in a separate file
    if iteration == 0:
        if not os.path.isdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Populations'):
            os.mkdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Populations')
        with open(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Populations/Population{repetition}.txt', 'w+') as f:
            for ind in population:
                f.write(f'{ind[0]}\t{ind[1]}\n')

    # write the solution population in a separate file
    if sol:
        if not os.path.isdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Solutions'):
            os.mkdir(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Solutions')
        with open(f'Output/n{arguments.pop_size}_mut-rate{arguments.pm * 100}/Solutions/Solution{repetition}.txt', 'w+') as f:
            for ind in population:
                f.write(f'{ind[0]}\t{ind[1]}\n')


def selection(population_fitness):
    """
    Rank-based selection of the mating pool
    1) Rank the population based on the fitness
    2) Give a selection probability to each individual
    3) Pick random individuals with the given selection probability
    """
    n = len(population_fitness)  # the number of ranks

    # rank the population based on fitness
    # give each individual a selection probability of (rank/rank_sum)
    p = []
    w = []
    for rank, ind_fitness in enumerate(sorted(population_fitness, key=lambda x: x[1]), 1):
        p.append(ind_fitness[0])
        w.append(float(rank / (n * (n - 1))))

    # select mating pool with the given selection probability
    # until mating pool is full
    pool = []
    for _ in range(n):
        c = random.choices(p, weights=w)
        pool.append(c[0])

    return pool


def crossover(pool, alpha):
    """
    Whole arithmetic crossover
    The mating pool is shuffled to make random parings of parents
    Divide genome of parents over the offspring with a factor alpha
    Two children are created out of two parents
    The two parents are two individuals adjacent in the mating pool list
    The whole population is replaced by the offspring
    """
    random.shuffle(pool)  # shuffle the mating pool

    # create offspring
    # go over the mating pool
    # divide the genome of the parents over the children with a factor alpha
    offspring = []
    for i in range(0, len(pool), 2):
        child1 = []
        child2 = []
        for j, gene in enumerate(pool[i]):
            child1.append(alpha * gene + (1 - alpha) * pool[i + 1][j])
            child2.append(alpha * pool[i + 1][j] + (1 - alpha) * gene)
        offspring.append(child1)
        offspring.append(child2)

    return offspring


def mutation(offspring, pm, iteration):
    """
    Creep mutational operator
    Add a random gaussian deviate to the specified number of genes
    The gaussian deviate gets smaller every generation
    Fine tunes the solution at the end
    """
    # number of mutations necessary
    nmut = int(len(offspring) * len(offspring[0]) * pm)
    used = []
    mut = 0
    while mut < nmut:
        # 0: mutation does not happen; 1: mutation happens
        mutate = random.randint(0, 1)
        if mutate == 1:
            ind = random.randint(0, len(offspring) - 1)  # random individual
            k = random.randint(0, 1)  # random gene to mutate
            if [ind, k] not in used:
                gene = offspring[ind][k]  # get the selected gene

                # add random gaussian deviate
                gene += random.gauss(mu=0, sigma=(1/(iteration + 1)))

                offspring[ind][k] = gene  # change the mutated gene
                used.append([ind, k])  # keep track already mutated genes
                mut += 1  # keep track how many genes already mutated

    return offspring


def check_term(population_fitness, stddev, nmax):
    """
     Check the termination criteria
     Based on the distribution of the fitness
     Returns True
        if stdev of the fitness is lower than the given threshold
        if the maximum of the fitness hasn't changed for min 5 iterations
     """

    return st.stdev([x[1] for x in population_fitness]) < stddev and nmax >= 5


def min_himmelblau():
    """
    Calculates the four global minima of the Himmelblau function
    Based on estimates, it searches the minima
    Initial estimation via Wolfram Alpha
    """
    x, y = sym.symbols("x y")
    f = (x**2 + y - 11)**2 + (x + y**2 - 7)**2
    gradient = sym.derive_by_array(f, (x, y))
    grad = sym.lambdify((x, y), gradient)
    min1 = fsolve(lambda v: grad(v[0], v[1]), (3, 2))
    min2 = fsolve(lambda v: grad(v[0], v[1]), (-3.77931, -3.28219))
    min3 = fsolve(lambda v: grad(v[0], v[1]), (-2.80512, 3.113131))
    min4 = fsolve(lambda v: grad(v[0], v[1]), (3.58443, -1.84813))

    return {'Global minimum number 1': list(min1), 'Global minimum number 2': list(min2),
            'Global minimum number 3': list(min3), 'Global minimum number 4': list(min4)}


def main():
    """
    Runs the algorithm
    1) parses the command line arguments
    2) generates the initial population
    3) calculates the fitness of the initial population
    4) calculates the maximum of the fitness values
    5) repeats the algorithm until the termination criteria are met
       or until 1 million iterations are reached
    6) gives a visual representation every npic generation
    7) checks if there is a new maximum of fitness
    8) keeps track on how long the current maximum goes along
    9) rank-based selection
    10) whole arithmetic crossover
    11) creep mutation
    12) calculate the fitness of the offspring (new population)
    13) the algorithm is repeated
    14) the whole experiment is repeated three times
    """

    # parse the command line arguments
    args = arg_parse()

    # generate a population with the given parameters
    if args.pop == "Random":
        init_population = make_random_init_pop(args.pop_size, 2, [-5, 5])
    else:
        assert os.path.isfile(args.pop), f'{args.pop} not found'
        init_population = init_pop(args.pop)

    for j in ['A', 'B', 'C']:  # repeat the algorithm three times
        print(f'\n\n***REPETITION {j}***\n\n')
        iter_max = 0
        i = 0
        population = init_population  # start repeat with same population
        f_pop = fitness(population)  # calculate fitness of initial population
        maxim = max([x[1] for x in f_pop])  # calculate the maximum fitness

        # repeat until termination criteria or 1 million iterations
        while not check_term(f_pop, args.stdev, iter_max) and i < 1000000:
            # visual representation every npic generation
            if i % args.npic == 0:
                visual_repr(population, i, j, args, st.stdev([x[1] for x in f_pop]))

            # check if there is a new maximal fitness
            if max([x[1] for x in f_pop]) > maxim:
                maxim = max([x[1] for x in f_pop])
                iter_max = 0
            else:  # keep track how long this maximum goes along
                iter_max += 1

            # rank based selection
            mate_pool = selection(f_pop)

            # whole arithmetic crossover
            offsp = crossover(mate_pool, args.alpha)

            # creep mutation
            population = mutation(offsp, args.pm, i)

            # calculate the fitness of the offspring (new population)
            f_pop = fitness(population)
            i += 1
        # visual representation of the last generation and the solution
        visual_repr(population, i, j, args, st.stdev([x[1] for x in f_pop]), True)
    print(min_himmelblau())


if __name__ == '__main__':
    main()
