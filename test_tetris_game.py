import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tetris_neuro_22 import (
    AgentGame,
    O,
    Piece,
    T,
    Z,
    average_scores_by_generation,
    convert_shape_format,
    create_grid,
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
        return tuple(float(index == action) for index in range(5))


class ValidSpaceTests(unittest.TestCase):
    def test_average_scores_by_generation_skips_empty_generations(self):
        first_generation = [
            SimpleNamespace(score=10),
            SimpleNamespace(score=20),
        ]
        second_generation = [SimpleNamespace(score=-2)]

        self.assertEqual(
            average_scores_by_generation(
                [first_generation, [], second_generation]
            ),
            [15, -2],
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

    def test_gravity_collision_locks_before_policy_action(self):
        game, net = self.make_game([0])
        game.current_piece.y = 20
        landed_positions = set(convert_shape_format(game.current_piece))

        with patch(
            'tetris_neuro_22.get_shape', return_value=Piece(5, 0, T)
        ):
            game.step(1000, 0.1)

        self.assertEqual(set(game.locked_positions), landed_positions)
        self.assertIs(net.observed_pieces[0], game.current_piece)
        self.assertEqual(game.current_piece.x, 4)

    def test_hard_drop_locks_piece_before_following_policy_decision(self):
        game, net = self.make_game([1, 0])
        dropped_piece = game.current_piece
        landed_positions = set()

        while valid_space(dropped_piece, game.grid):
            dropped_piece.y += 1
        dropped_piece.y -= 1
        landed_positions.update(convert_shape_format(dropped_piece))
        dropped_piece.y = 0

        with patch(
            'tetris_neuro_22.get_shape', return_value=Piece(5, 0, T)
        ):
            game.step(0, 1)

        self.assertEqual(set(game.locked_positions), landed_positions)
        self.assertIsNot(game.current_piece, net.observed_pieces[0])
        self.assertEqual(game.current_piece.x, 5)

        game.step(0, 1)

        self.assertIs(net.observed_pieces[1], game.current_piece)
        for x, y in landed_positions:
            self.assertNotEqual(net.observed_grids[1][y][x], (0, 0, 0))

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
        game.step(700, 0.1)

        self.assertEqual(len(net.saved_scores), 1)
        self.assertEqual(net.saved_scores[0][4], 9)
        self.assertEqual(net.saved_scores[0][5], 10)

    def test_seed_reproduces_piece_sequences(self):
        first = generate_piece_sequences(2, 10, random.Random(123))
        repeated = generate_piece_sequences(2, 10, random.Random(123))
        different = generate_piece_sequences(2, 10, random.Random(124))

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, different)

    def test_validation_uses_held_out_games_without_changing_fitness(self):
        net = StubNetwork([1])
        net.score = 900

        result = validate_agents([net], ((3,),), fall_speed=1)

        self.assertEqual(result, [(net, 100)])
        self.assertEqual(net.score, 900)


if __name__ == '__main__':
    unittest.main()
