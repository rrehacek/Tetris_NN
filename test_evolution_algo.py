import unittest
from unittest.mock import patch

import numpy as np

from evolution_algo import EvolutionAlgorithm
from neural_network import (
    Layer,
    NeuralNetwork,
    count_bumpiness,
    count_holes,
)
from tetris_neuro_22 import AgentGame, OUTPUT_ACTIONS, select_action


class NeuralNetworkTests(unittest.TestCase):
    def test_holes_are_empty_cells_below_occupied_cells(self):
        grid = [[(0, 0, 0) for _ in range(3)] for _ in range(4)]
        grid[1][0] = (255, 0, 0)
        grid[3][1] = (0, 255, 0)

        self.assertEqual(count_holes(grid), 2)

    def test_bumpiness_is_sum_of_adjacent_column_height_differences(self):
        grid = [[(0, 0, 0) for _ in range(4)] for _ in range(4)]
        grid[1][0] = (255, 0, 0)
        grid[3][1] = (0, 255, 0)
        grid[2][3] = (0, 0, 255)

        self.assertEqual(count_bumpiness(grid), 5)
        self.assertEqual(count_bumpiness([[(0, 0, 0)]]), 0)

    def test_holes_reduce_fitness_when_saving_score(self):
        net = NeuralNetwork()

        net.save_score(10, 5, 2, 500, number_of_holes=2)

        self.assertEqual(net.score, 300)
        self.assertEqual(net.number_of_holes, 2)

    def test_holes_and_bumpiness_reduce_training_fitness(self):
        net = NeuralNetwork()

        net.save_score(10, 5, 2, 500, number_of_holes=2, bumpiness=3)

        self.assertEqual(net.score, 0)
        self.assertEqual(net.number_of_holes, 2)
        self.assertEqual(net.bumpiness, 3)

    def test_per_game_logs_are_opt_in(self):
        with patch('builtins.print') as print_mock:
            game = AgentGame(object(), 20, None)
            game.finish_game()
            print_mock.assert_not_called()

            logged_game = AgentGame(
                object(), 53, None, log_game_results=True
            )
            logged_game.score = 900
            logged_game.score_of_fallen_pieces = 9
            logged_game.finish_game()

        print_mock.assert_called_once()
        self.assertIn('Agent 53, game 1/', print_mock.call_args.args[0])
        self.assertIn('score=900, pieces=9, lines=0', print_mock.call_args.args[0])

    def test_action_selection_returns_one_action_including_no_op(self):
        self.assertEqual(len(OUTPUT_ACTIONS), 5)
        self.assertEqual(
            select_action((0.9, 0.8, 0.1, 0.2, 0.3)),
            0,
        )
        self.assertEqual(
            select_action((0.1, 0.2, 0.3, 0.4, 0.8)),
            4,
        )

    def test_layer_forward_adds_per_neuron_bias(self):
        layer = Layer(2, 2)
        layer.weights = np.array([[1.0, 2.0], [3.0, 4.0]])
        layer.biases = np.array([0.5, -0.5])

        layer.forward(np.array([2.0, 1.0]))

        np.testing.assert_array_equal(layer.output, [5.5, 7.5])

    def test_board_and_column_height_inputs_are_normalized(self):
        class Piece:
            shape = [object(), object()]
            shape_index = 2
            rotation = 1
            x = 5
            y = 10

        grid = [[(0, 0, 0) for _ in range(10)] for _ in range(20)]
        grid[2][0] = (255, 0, 0)
        grid[10][0] = (255, 0, 0)
        grid[4][1] = (0, 255, 0)

        net = NeuralNetwork()
        net.read_inputs(grid, Piece(), Piece())

        self.assertEqual(len(net.inputs), 230)
        self.assertEqual(net.inputs[0], 0)
        self.assertEqual(net.inputs[10], 0)
        self.assertEqual(net.inputs[20], 1)
        self.assertEqual(net.inputs[200:210], [0.9, 0.8] + [0.0] * 8)
        self.assertTrue(all(0 <= value <= 1 for value in net.inputs))


class EvolutionAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.evolution = EvolutionAlgorithm()
        self.evolution.number_of_agents = 20
        self.evolution.populate_list_of_neural_nets()

        for score, agent in enumerate(self.evolution.list_of_neural_nets):
            agent.score = score
            for layer in agent.layers:
                layer.weights.fill(score)
                layer.biases.fill(score)

        self.evolution.save_last_generation()
        self.evolution.choose_the_best_agent()

    def test_crossover_randomly_mixes_genes_from_one_parent_pair_per_child(self):
        sampled_pools = []

        def choose_last_two(parents, count):
            sampled_pools.append(parents)
            self.assertEqual(count, 2)
            return parents[-2:]

        with patch('evolution_algo.random.sample', side_effect=choose_last_two):
            np.random.seed(123)
            self.evolution.crossover()

        self.assertEqual(len(sampled_pools), 10)
        self.assertTrue(all(len(pool) == 10 for pool in sampled_pools))

        for child in self.evolution.list_of_neural_nets[10:]:
            for layer in child.layers:
                self.assertLessEqual(set(np.unique(layer.weights)), {10, 11})
                self.assertLessEqual(set(np.unique(layer.biases)), {10, 11})
                self.assertEqual(np.unique(layer.weights).size, 2)
        for layer_index in range(3):
            child_biases = [
                bias
                for child in self.evolution.list_of_neural_nets[10:]
                for bias in child.layers[layer_index].biases
            ]
            self.assertEqual(np.unique(child_biases).size, 2)

    def test_mutation_preserves_elites_and_perturbs_other_weights_independently(self):
        before = [
            [
                (layer.weights.copy(), layer.biases.copy())
                for layer in agent.layers
            ]
            for agent in self.evolution.new_generation
        ]
        np.random.seed(123)

        self.evolution.mutate()

        for agent_index in range(2):
            for layer_index, layer in enumerate(self.evolution.new_generation[agent_index].layers):
                np.testing.assert_array_equal(
                    layer.weights, before[agent_index][layer_index][0]
                )
                np.testing.assert_array_equal(
                    layer.biases, before[agent_index][layer_index][1]
                )

        for agent_index in range(2, len(self.evolution.new_generation)):
            self.assertTrue(any(
                not np.array_equal(
                    layer.weights, before[agent_index][layer_index][0]
                )
                for layer_index, layer in enumerate(self.evolution.new_generation[agent_index].layers)
            ))
            self.assertTrue(any(
                not np.array_equal(
                    layer.biases, before[agent_index][layer_index][1]
                )
                for layer_index, layer in enumerate(self.evolution.new_generation[agent_index].layers)
            ))

        mutated_row = self.evolution.new_generation[2].layers[0].weights[0]
        self.assertGreater(np.unique(mutated_row).size, 1)


if __name__ == '__main__':
    unittest.main()
