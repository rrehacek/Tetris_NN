import unittest
from unittest.mock import patch

from tetris_neuro_22 import (
    AgentGame,
    O,
    Piece,
    T,
    Z,
    convert_shape_format,
    create_grid,
    valid_space,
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


if __name__ == '__main__':
    unittest.main()
