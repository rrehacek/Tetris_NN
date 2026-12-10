import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from neural_network import INPUT_COUNT, OUTPUT_COUNT, Layer, NeuralNetwork
from tetris_neuro_22 import (
    AgentGame,
    O,
    Piece,
    T,
    Z,
    average_scores_by_generation,
    convert_shape_format,
    create_grid,
    evaluated_agent_scores,
    generate_piece_sequences,
    valid_space,
    validate_agents,
)


class StubLayer:
    def __init__(self):
        self.output = []

    def forward(self, inputs):
        self.output = inputs

    def activation_ReLU(self, output):
        pass

    def activation_sigmoid(self, output):
        pass


class StubNetwork:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.inputs = []
        self.layers = [StubLayer(), StubLayer(), StubLayer()]
        self.observed_pieces = []
        self.observed_grids = []

    def read_inputs(self, grid, current_piece, next_piece):
        self.observed_pieces.append(current_piece)
        self.observed_grids.append([row[:] for row in grid])

    def get_outputs(self):
        action = next(self.actions)
        return tuple(
            float(index == action) for index in range(OUTPUT_COUNT)
        )


class ValidSpaceTests(unittest.TestCase):
    def test_average_scores_by_generation_skips_empty_generations(self):
        self.assertEqual(
            average_scores_by_generation(
                [[10, 20], [], [-2]]
            ),
            [15, -2],
        )

    def test_average_scores_excludes_agents_without_completed_evaluations(self):
        generation = [
            SimpleNamespace(score=30, evaluated=True),
            SimpleNamespace(score=0, evaluated=False),
            SimpleNamespace(score=0, evaluated=True),
        ]

        self.assertEqual(evaluated_agent_scores(generation), [30, 0])
        self.assertEqual(
            average_scores_by_generation(
                [evaluated_agent_scores(generation)]
            ),
            [15],
        )

    def test_spawn_above_board_is_allowed_when_piece_stays_within_columns(self):
        self.assertTrue(valid_space(Piece(5, 0, Z), create_grid()))

    def test_piece_cannot_extend_outside_left_boundary_above_board(self):
        self.assertFalse(valid_space(Piece(0, 0, Z), create_grid()))

    def test_piece_cannot_extend_outside_right_boundary_above_board(self):
        self.assertFalse(valid_space(Piece(9, 0, Z), create_grid()))


class PieceLockingTests(unittest.TestCase):
    def make_game(self, actions):
        net = StubNetwork(actions)
        game = AgentGame(net, 1, None)
        game.current_piece = Piece(5, 0, O)
        game.next_piece = Piece(5, 0, Z)
        game.locked_positions = {}
        game.grid = create_grid()
        return game, net

    def test_network_selects_rotation_and_column_and_locks_piece(self):
        game, net = self.make_game([24])
        game.current_piece = Piece(5, 0, T)
        placed_piece = game.current_piece

        game.step(100)

        self.assertEqual(placed_piece.rotation, 2)
        self.assertEqual(
            min(x for x, _ in convert_shape_format(placed_piece)),
            4,
        )
        self.assertEqual(len(net.observed_pieces), 1)

    def test_real_network_scores_legal_placements(self):
        net = NeuralNetwork()
        net.layers = [
            Layer(INPUT_COUNT, 100),
            Layer(100, 10),
            Layer(10, OUTPUT_COUNT),
        ]
        game = AgentGame(net, 1, None, piece_sequences=((0,),))

        game.step(0)

        self.assertEqual(len(net.inputs), INPUT_COUNT)
        self.assertEqual(len(net.get_outputs()), OUTPUT_COUNT)
        self.assertIsNotNone(game.selected_placement_index)
        self.assertTrue(valid_space(game.current_piece, game.grid))

        for _ in range(25):
            game.step(100)
            if game.round_over:
                break

        self.assertEqual(game.pieces_placed, 1)
        self.assertTrue(game.round_over)

    def test_placement_selection_uses_linear_scores_and_ignores_invalid_moves(self):
        game, net = self.make_game([0])
        outputs = [-2.0] * OUTPUT_COUNT
        outputs[9] = 100.0
        outputs[6] = 1.5
        net.get_outputs = lambda: tuple(outputs)

        with patch.object(
            net.layers[2],
            'activation_sigmoid',
            side_effect=AssertionError('Output scores must remain linear.'),
        ):
            game.step(0)

        self.assertEqual(min(x for x, _ in game.locked_positions), 6)
        self.assertEqual(game.selected_placement_index, 6)

    def test_selected_piece_is_hard_dropped_into_chosen_column(self):
        game, net = self.make_game([6])
        placed_piece = game.current_piece

        game.step(0)

        self.assertEqual(game.pieces_placed, 1)
        self.assertEqual(
            set(game.locked_positions),
            set(convert_shape_format(placed_piece)),
        )
        self.assertEqual(
            min(x for x, _ in game.locked_positions),
            6,
        )
        self.assertEqual(len(net.observed_pieces), 1)

    def test_agents_receive_the_same_piece_sequence(self):
        sequences = generate_piece_sequences(2, 10, random.Random(123))
        first = AgentGame(
            StubNetwork([]), 1, None, piece_sequences=sequences
        )
        second = AgentGame(
            StubNetwork([]), 2, None, piece_sequences=sequences
        )

        self.assertEqual(
            first.current_piece.shape_index,
            second.current_piece.shape_index,
        )
        self.assertEqual(
            first.next_piece.shape_index,
            second.next_piece.shape_index,
        )
        self.assertEqual(
            first.create_next_piece().shape_index,
            second.create_next_piece().shape_index,
        )

    def test_finished_game_records_holes_from_locked_board(self):
        game = AgentGame(StubNetwork([]), 1, None)
        game.locked_positions = {(0, 10): (255, 0, 0)}

        game.finish_game()

        self.assertEqual(game.game_results[0][4], 9)
        self.assertEqual(game.game_results[0][5], 10)

    def test_finished_game_passes_bumpiness_to_training_score(self):
        class RecordingNetwork:
            def __init__(self):
                self.saved_scores = []

            def save_score(self, *scores):
                self.saved_scores.append(scores)

        net = RecordingNetwork()
        game = AgentGame(
            net, 1, None, piece_sequences=((0,),)
        )
        game.locked_positions = {(0, 10): (255, 0, 0)}

        game.finish_game()
        game.step(700)

        self.assertEqual(len(net.saved_scores), 1)
        self.assertEqual(net.saved_scores[0][4], 9)
        self.assertEqual(net.saved_scores[0][5], 10)

    def test_piece_lock_applies_board_penalties_to_fitness_immediately(self):
        game, _ = self.make_game([])
        game.current_piece.y = 10

        with patch('tetris_neuro_22.count_holes', return_value=2), patch(
            'tetris_neuro_22.count_bumpiness', return_value=3
        ):
            game.lock_current_piece()

        self.assertEqual(game.score, 10)
        self.assertEqual(game.fitness_score, -490)

    def test_seed_reproduces_piece_sequences(self):
        first = generate_piece_sequences(2, 10, random.Random(123))
        repeated = generate_piece_sequences(2, 10, random.Random(123))
        different = generate_piece_sequences(2, 10, random.Random(124))

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, different)

    def test_validation_uses_held_out_games_without_changing_fitness(self):
        net = StubNetwork([1])
        net.score = 900

        result = validate_agents([net], ((3,),))

        self.assertEqual(result, [(net, -390)])
        self.assertEqual(net.score, 900)


if __name__ == '__main__':
    unittest.main()
