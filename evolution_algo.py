#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 22 20:33:53 2020

@author: radekrehacek
"""

from neural_network import INPUT_COUNT, Layer, NeuralNetwork
import copy
import numpy as np
import random
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

ELITE_COUNT = 2
MUTATION_RATE = 0.1
MUTATION_SCALE = 0.2


class EvolutionAlgorithm():
    def __init__(self):
        self.number_of_agents = None
        self.number_of_generations = None
        
        self.sorted_by_level = None
        self.sorted_by_pieces = None
        
        self.new_generation = None
        
        self.list_of_neural_nets = []
        self.list_of_all_generations = []
        
        self.terminate = False
        self.fall_speed = 0.1


    def populate_list_of_neural_nets(self):
        for _ in range(self.number_of_agents):
            
            net = NeuralNetwork()
            
            layer1 = Layer(INPUT_COUNT, 100)
            layer2 = Layer(100, 10)
            layer3 = Layer(10, 4)

            net.layers.append(layer1)
            net.layers.append(layer2)
            net.layers.append(layer3)
            
            self.list_of_neural_nets.append(net)


    def save_last_generation(self):
        self.list_of_all_generations.append(self.list_of_neural_nets)
        
        #Create new generation according to score
        self.new_generation = []


    def choose_the_best_agent(self):
        #Sort by score
        self.sorted_by_score = sorted(self.list_of_neural_nets, key=lambda x: x.score, reverse=True)
        
        
        for agent in self.sorted_by_score[:int(len(self.sorted_by_score)/2)]:
            self.new_generation.append(copy.deepcopy(agent))
            
        for agent in self.new_generation:
            agent.clear_score()
    
    
    def crossover(self):
        parents = list(self.new_generation)
        if self.number_of_agents > len(parents) and len(parents) < 2:
            raise ValueError("Crossover requires at least two selected parents.")

        while len(self.new_generation) < self.number_of_agents:
            parent_0, parent_1 = random.sample(parents, 2)
            net = NeuralNetwork()
            
            layer1 = Layer(INPUT_COUNT, 100)
            layer2 = Layer(100, 10)
            layer3 = Layer(10, 4)

            net.layers.append(layer1)
            net.layers.append(layer2)
            net.layers.append(layer3)
            
            for i, layer in enumerate(net.layers):
                random_place_in_genom = random.randint(1, len(layer.weights)-1)

                layer.weights = np.concatenate((
                    parent_0.layers[i].weights[:random_place_in_genom],
                    parent_1.layers[i].weights[random_place_in_genom:],
                ))
                bias_split = random.randint(1, len(layer.biases) - 1)
                layer.biases = np.concatenate((
                    parent_0.layers[i].biases[:bias_split],
                    parent_1.layers[i].biases[bias_split:],
                ))

            self.new_generation.append(net)
            
            
        print(f"\nNumber of agents for next generation: {len(self.list_of_neural_nets)}")
        
        self.list_of_neural_nets = []
        self.list_of_neural_nets = copy.deepcopy(self.new_generation)
    
    
    def mutate(self):
        for agent_index, agent in enumerate(self.new_generation):
            if agent_index < ELITE_COUNT:
                continue

            for layer in agent.layers:
                mutation_mask = np.random.random(layer.weights.shape) < MUTATION_RATE
                mutation_noise = np.random.randn(*layer.weights.shape)
                layer.weights += (
                    MUTATION_SCALE * mutation_mask * mutation_noise
                )
                bias_mask = np.random.random(layer.biases.shape) < MUTATION_RATE
                bias_noise = np.random.randn(*layer.biases.shape)
                layer.biases += MUTATION_SCALE * bias_mask * bias_noise

        
    def final_results(self):
        #Summarize overal results
        if self.terminate == True:
            print("\n\n----------- TERMINATED -----------")
        print("\n\n-------------- Results --------------")
        print("\nScore pieces:")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"\n{i+1}.generation: ", end="", flush=True)
            for agent in generation:
                print(agent.get_score()[-3], end=", ", flush=True)
        
        
        print("\n\n\nScore levels:")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"\n{i+1}.generation: ", end="", flush=True)
            for agent in generation:
                print(agent.get_score()[-2], end=", ", flush=True)
        
        
        print("\n\n\nScore:")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"\n{i+1}.generation: ", end="", flush=True)
            for agent in generation:
                print(agent.get_score()[-1], end=", ", flush=True)
        
        
        print("\n\n\nAverage piece score per generation:\n")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"{i+1}.generation: ", end="", flush=True)
            
            sum_of_piece_score = 0
            
            for agent in generation:
                sum_of_piece_score += agent.get_score()[-3]
                
            print(sum_of_piece_score/len(generation))
        
        
        print("\n\nAverage level score per generation:\n")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"{i+1}.generation: ", end="", flush=True)
            
            sum_of_level_score = 0
            
            for agent in generation:
                sum_of_level_score += agent.get_score()[-2]
                
            print(sum_of_level_score/len(generation))
        
        
        print("\n\nAverage score per generation:\n")
        for i, generation in enumerate(self.list_of_all_generations):
            print(f"{i+1}.generation: ", end="", flush=True)
            
            sum_of_score = 0
            
            for agent in generation:
                sum_of_score += agent.get_score()[-1]
                
            print(sum_of_score/len(generation))



        # y_axis = []
        # for generation in self.list_of_all_generations:
        #     for agent in generation:
        #         y_axis.append(agent.score)
                
        # x_axis = [i for i in range(len(y_axis))]
                

        # fig, ax = plt.subplots()
        # ax.plot(x_axis, y_axis)
        
        # ax.set(xlabel='agents', ylabel='avg score',
        #        title='Avg score of each agent through generations')
        # ax.grid()
        
        # plt.show()
        














