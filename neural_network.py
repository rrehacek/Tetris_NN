#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 31 16:19:42 2020

@author: radekrehacek
"""

import numpy as np

SHAPE_COUNT = 7
BOARD_WIDTH = 10
BOARD_HEIGHT = 20
ROTATION_COUNT = 4
INPUT_COUNT = (
    BOARD_WIDTH * 2 + SHAPE_COUNT * 2
)
OUTPUT_COUNT = BOARD_WIDTH * ROTATION_COUNT
HOLE_PENALTY = 100
BUMPINESS_PENALTY = 100


def get_column_metrics(grid):
    column_heights = []
    column_holes = []
    for column in zip(*grid):
        occupied_above = False
        height = 0
        holes = 0
        for row, cell in enumerate(column):
            if cell != (0, 0, 0):
                occupied_above = True
                if height == 0:
                    height = len(column) - row
            elif occupied_above:
                holes += 1
        column_heights.append(height)
        column_holes.append(holes)
    return column_heights, column_holes


def count_holes(grid):
    _, column_holes = get_column_metrics(grid)
    return sum(column_holes)


def count_bumpiness(grid):
    column_heights, _ = get_column_metrics(grid)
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
        self.evaluated = False

    def read_inputs(self, grid, current_piece, next_piece):
        column_heights, column_holes = get_column_metrics(grid)
        self.column_heights = column_heights
        self.inputs = [height / BOARD_HEIGHT for height in column_heights]
        self.inputs.extend(
            holes / BOARD_HEIGHT for holes in column_holes
        )

        for piece in (current_piece, next_piece):
            self.inputs.extend(
                1 if shape_index == piece.shape_index else 0
                for shape_index in range(SHAPE_COUNT)
            )
        
    def get_outputs(self):
        return tuple(self.layers[-1].output)

        
    def save_score(
        self, time, piece, level, score, number_of_holes=0, bumpiness=0
    ):
        self.time_score += time
        self.piece_score += piece
        self.level_score += level      
        self.score += score
        self.number_of_holes += number_of_holes
        self.bumpiness += bumpiness
        self.evaluated = True
        

    def get_score(self):
        return self.time_score, self.piece_score, self.level_score, self.score       


    def clear_score(self):
        self.time_score = 0
        self.piece_score = 0
        self.level_score = 0
        self.score = 0
        self.number_of_holes = 0
        self.bumpiness = 0
        self.evaluated = False
        
            
                    
        
        
        
        
        
        
        