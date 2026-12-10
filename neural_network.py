#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 31 16:19:42 2020

@author: radekrehacek
"""

import numpy as np

INPUT_COUNT = 230
OUTPUT_COUNT = 5
SHAPE_COUNT = 7
HOLE_PENALTY = 100
BUMPINESS_PENALTY = 100


def count_holes(grid):
    holes = 0
    for column in zip(*grid):
        occupied_above = False
        for cell in column:
            if cell != (0, 0, 0):
                occupied_above = True
            elif occupied_above:
                holes += 1
    return holes


def count_bumpiness(grid):
    column_heights = []
    for column in zip(*grid):
        height = next(
            (
                len(column) - row
                for row, cell in enumerate(column)
                if cell != (0, 0, 0)
            ),
            0,
        )
        column_heights.append(height)
    return sum(
        abs(left - right)
        for left, right in zip(column_heights, column_heights[1:])
    )


class Layer():
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros(n_neurons)
    
    
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
    
    
    def activation_ReLU(self, inputs):
        self.output = np.maximum(0, inputs)


    def activation_sigmoid(self, inputs):
        self.output = 1/(1+np.exp(-inputs))



class NeuralNetwork():
    INPUT_COUNT = INPUT_COUNT

    def __init__(self):
        self.layers = []
        self.time_score = 0
        self.piece_score = 0
        self.level_score = 0
        self.score = 0
        self.number_of_holes = 0
        self.bumpiness = 0

    def read_inputs(self, grid, current_piece, next_piece):
        self.inputs = []
        # Create a vector out of grid and use it as an input
        for row in grid:
            for cell in row:
                # print("1" if cell != (0,0,0) else "0")
                self.inputs.append(1 if cell != (0,0,0) else 0)


        self.collumns_heights = [0 for _ in range(10)]

        # Read height of each collumn and use it as another 10 inputs
        for i_row, row in enumerate(grid):
            for i_cell, cell in enumerate(row):
                if cell != (0,0,0):
                    if self.collumns_heights[i_cell] == 0:
                        self.collumns_heights[i_cell] = 20-i_row
                        # print(f"Height of col: {self.collumns_heights[i_cell]}")
                        
                        # for i in range(1, 20-i_row):
                        #     if grid[i_row-i][i_cell] == (0,0,0):
                        #         self.number_of_holes += 1
                        #         print(self.number_of_holes)
                                
                        break
        
                    
        
        
        self.inputs.extend(height / 20 for height in self.collumns_heights)

        for piece in (current_piece, next_piece):
            self.inputs.extend(
                1 if shape_index == piece.shape_index else 0
                for shape_index in range(SHAPE_COUNT)
            )

        current_rotation = current_piece.rotation % len(current_piece.shape)
        self.inputs.extend(
            1 if rotation == current_rotation else 0
            for rotation in range(4)
        )
        self.inputs.extend((
            max(0, min(1, current_piece.x / 10)),
            max(0, min(1, current_piece.y / 20)),
        ))
        
    def get_outputs(self):
        return tuple(self.layers[-1].output)

        
    def save_score(
        self, time, piece, level, score, number_of_holes=0, bumpiness=0
    ):
        self.time_score += time
        self.piece_score += piece
        self.level_score += level      
        self.score += (
            score
            - HOLE_PENALTY * number_of_holes
            - BUMPINESS_PENALTY * bumpiness
        )
        self.number_of_holes += number_of_holes
        self.bumpiness += bumpiness
        

    def get_score(self):
        return self.time_score, self.piece_score, self.level_score, self.score       


    def clear_score(self):
        self.time_score = 0
        self.piece_score = 0
        self.level_score = 0
        self.score = 0
        self.number_of_holes = 0
        self.bumpiness = 0
        
            
                    
        
        
        
        
        
        
        