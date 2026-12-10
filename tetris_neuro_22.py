# -*- coding: utf-8 -*-
"""
Created on Mon May 18 21:18:10 2020

@author: Radek
"""

import argparse
import pygame
from pygame._sdl2.video import Renderer, Texture, Window
import random
from evolution_algo import EvolutionAlgorithm
from neural_network import (
    BOARD_WIDTH,
    BUMPINESS_PENALTY,
    HOLE_PENALTY,
    OUTPUT_COUNT,
    ROTATION_COUNT,
    count_bumpiness,
    count_holes,
)
import time


"""
10 x 20 square grid
shapes: S, Z, I, O, J, L, T
represented in order by 0 - 6
"""

# GLOBALS VARS
s_width = 540
s_height = 660
play_width = 200
play_height = 400
block_size = 20
NUMBER_OF_AGENTS_IN_GENERATION = 20
NUMBER_OF_GENERATIONS = 1000
GAMES_PER_AGENT = 3
PIECES_PER_GAME = 1000
VALIDATION_AGENT_COUNT = 10
AGENTS_PER_BATCH = 10
SIMULATION_STEP_MS = 1000 / 60
PIECE_PLACEMENT_REWARD = 10

top_left_x = (s_width - play_width) // 2
top_left_y = s_height - play_height


# SHAPE FORMATS

S = [['.....', 
      '.....', 
      '..00.', 
      '.00..', 
      '.....'],
     ['.....',
      '..0..',
      '..00.',
      '...0.',
      '.....']]
 
Z = [['.....',
      '.....',
      '.00..',
      '..00.',
      '.....'],
     ['.....',
      '..0..',
      '.00..',
      '.0...',
      '.....']]
 
I = [['..0..',
      '..0..',
      '..0..',
      '..0..',
      '.....'],
     ['.....',
      '0000.',
      '.....',
      '.....',
      '.....']]
 
O = [['.....',
      '.....',
      '.00..',
      '.00..',
      '.....']]
 
J = [['.....',
      '.0...',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..00.',
      '..0..',
      '..0..',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '...0.',
      '.....'],
     ['.....',
      '..0..',
      '..0..',
      '.00..',
      '.....']]
 
L = [['.....',
      '...0.',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..0..',
      '..0..',
      '..00.',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '.0...',
      '.....'],
     ['.....',
      '.00..',
      '..0..',
      '..0..',
      '.....']]
 
T = [['.....',
      '..0..',
      '.000.',
      '.....',
      '.....'],
     ['.....',
      '..0..',
      '..00.',
      '..0..',
      '.....'],
     ['.....',
      '.....',
      '.000.',
      '..0..',
      '.....'],
     ['.....',
      '..0..',
      '.00..',
      '..0..',
      '.....']]
 
shapes = [S, Z, I, O, J, L, T]
shape_colors = [(0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 165, 0), (0, 0, 255), (128, 0, 128)]
OUTPUT_ACTIONS = tuple(
    f"R{rotation} C{column}"
    for rotation in range(ROTATION_COUNT)
    for column in range(BOARD_WIDTH)
)
# index 0 - 6 represent shape
 
 
class Piece(object):
    rows = 20  # y
    columns = 10  # x
 
    def __init__(self, column, row, shape):
        self.x = column
        self.y = row
        self.shape = shape
        self.shape_index = shapes.index(shape)
        self.color = shape_colors[shapes.index(shape)]
        self.rotation = 0  # number from 0-3
 
 
def create_grid(locked_positions={}):
    grid = [[(0,0,0) for x in range(10)] for x in range(20)]
 
    for i in range(len(grid)):
        for j in range(len(grid[i])):
            if (j,i) in locked_positions:
                c = locked_positions[(j,i)]
                grid[i][j] = c
    return grid
 
 
def convert_shape_format(shape):
    positions = []
    format = shape.shape[shape.rotation % len(shape.shape)]
 
    for i, line in enumerate(format):
        row = list(line)
        for j, column in enumerate(row):
            if column == '0':
                positions.append((shape.x + j, shape.y + i))
 
    for i, pos in enumerate(positions):
        positions[i] = (pos[0] - 2, pos[1] - 4)
 
    return positions
 
 
def valid_space(shape, grid):
    formatted = convert_shape_format(shape)
 
    for x, y in formatted:
        if x < 0 or x >= 10 or y >= 20:
            return False
        if y >= 0 and grid[y][x] != (0,0,0):
            return False
 
    return True
 
 
def check_lost(positions):
    for pos in positions:
        x, y = pos
        if y < 1:
            return True
    return False
 
 
def get_shape():
    global shapes, shape_colors
 
    return Piece(5, 0, random.choice(shapes))
 
 
def generate_piece_sequences(game_count, pieces_per_game, rng=None):
    if game_count < 1 or pieces_per_game < 1:
        raise ValueError("Game and piece counts must both be positive.")

    rng = rng if rng is not None else random.Random()
    return tuple(
        tuple(rng.randrange(len(shapes)) for _ in range(pieces_per_game))
        for _ in range(game_count)
    )


def evaluated_agent_scores(agents):
    return [agent.score for agent in agents if agent.evaluated]


def average_scores_by_generation(generations):
    return [
        sum(scores) / len(scores)
        for scores in generations
        if scores
    ]


def show_training_plot(progress_queue, window_position=None):
    import queue

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots()
    scores_by_generation = {}
    training_complete = False
    animation = None

    def update_plot(_):
        nonlocal training_complete

        while True:
            try:
                message = progress_queue.get_nowait()
            except queue.Empty:
                break

            if message is None:
                training_complete = True
                continue

            generation_number, evaluated_scores = message
            scores_by_generation[generation_number] = evaluated_scores

        ax.clear()
        generations = sorted(scores_by_generation)
        generation_scores = average_scores_by_generation(
            [scores_by_generation[number] for number in generations]
        )
        if generation_scores:
            ax.plot(generations, generation_scores)
        else:
            ax.text(
                0.5,
                0.5,
                'Waiting for completed agent evaluations',
                ha='center',
                va='center',
                transform=ax.transAxes,
            )
        ax.set(
            xlabel='generation',
            ylabel=(
                'average fitness per evaluated agent '
                f'({GAMES_PER_AGENT} games)'
            ),
            title='Average agent fitness by generation',
        )
        ax.grid()

        if training_complete and animation is not None:
            animation.event_source.stop()

    animation = FuncAnimation(fig, update_plot, interval=250)
    if window_position is not None:
        window = getattr(fig.canvas.manager, 'window', None)
        if hasattr(window, 'wm_geometry'):
            window.wm_geometry(
                f'+{window_position[0]}+{window_position[1]}'
            )
    plt.tight_layout()
    plt.show()


def draw_text_middle(text, size, color, surface):
    font = pygame.font.SysFont('comicsans', size, bold=True)
    label = font.render(text, 1, color)
 
    surface.blit(label, (top_left_x + play_width/2 - (label.get_width() / 2), top_left_y + play_height/2 - label.get_height()/2))
 
 
def draw_grid(surface, row, col):
    sx = top_left_x
    sy = top_left_y
    for i in range(row):
        pygame.draw.line(surface, (128,128,128), (sx, sy+ i*block_size), (sx + play_width, sy + i * block_size))  # horizontal lines
        for j in range(col):
            pygame.draw.line(surface, (128,128,128), (sx + j * block_size, sy), (sx + j * block_size, sy + play_height))  # vertical lines
 
 
def clear_rows(grid, locked):
    # need to see if row is clear the shift every other row above down one
    score = 0
    level = 0
    inc = 0
    for i in range(len(grid)-1,-1,-1):
        row = grid[i]
        if (0, 0, 0) not in row:
            inc += 1
            level += 1
            score += 10000
            # add positions to remove from locked
            ind = i
            for j in range(len(row)):
                try:
                    del locked[(j, i)]
                except:
                    continue
    if inc > 0:
        for key in sorted(list(locked), key=lambda x: x[1])[::-1]:
            x, y = key
            if y < ind:
                newKey = (x, y + inc)
                locked[newKey] = locked.pop(key)
    
    return score, level
 
 
def draw_shape_preview(shape, label_text, surface, y):
    font = pygame.font.SysFont('comicsans', 20)
    label = font.render(label_text, 1, (255,255,255))
    sx = top_left_x + play_width + 30
    sy = y
    format = shape.shape[shape.rotation % len(shape.shape)]
 
    for i, line in enumerate(format):
        row = list(line)
        for j, column in enumerate(row):
            if column == '0':
                pygame.draw.rect(surface, shape.color, (sx + j*block_size, sy + i*block_size, block_size, block_size), 0)
 
    surface.blit(label, (sx + 10, sy- 30))
 
 
def draw_next_shape(shape, surface):
    draw_shape_preview(shape, 'Next Shape', surface, 440)


def select_action(outputs, legal_actions=None):
    if legal_actions is None:
        legal_actions = range(len(outputs))
    else:
        legal_actions = tuple(legal_actions)
        if not legal_actions:
            raise ValueError("At least one legal action is required.")
    return max(legal_actions, key=outputs.__getitem__)


def draw_score(score, surface):
    font = pygame.font.SysFont('comicsans', 24)
    label = font.render(f'Score: {score}', 1, (255,255,255))
    sx = top_left_x + play_width + 30
    surface.blit(label, (sx + 10, 40))


def draw_window(surface, board):
    surface.fill((0,0,0))
    # Tetris Title
    font = pygame.font.SysFont('comicsans', 60)
    label = font.render('TETRIS', 1, (255,255,255))
 
    surface.blit(label, (top_left_x + play_width / 2 - (label.get_width() / 2), 30))
 
    for i in range(len(board)):
        for j in range(len(board[i])):
            pygame.draw.rect(surface, board[i][j], (top_left_x + j*block_size, top_left_y + i*block_size, block_size, block_size), 0)
 
    # draw grid and border
    draw_grid(surface, 20, 10)
    pygame.draw.rect(surface, (255, 0, 0), (top_left_x, top_left_y, play_width, play_height), 5)
    # pygame.display.update()
 

def draw_neural_net(win, grid, net, selected_action=None):
    
    #Get grid inputs
    outputs = net.get_outputs()
    
    win_height = win.get_height()
    win_width = win.get_width()
    
    #From 10 to "(win_width/2)-300"
    x_start_point = 10
    x_end_point = (win_width/2)-200
    
    y_start_point = 10
    y_end_point = win_height-10
    
    h = y_end_point - y_start_point
    
    #Height of one square (input)
    y_scale = int(h/len(net.inputs))
    input_y_origin = (h - len(net.inputs) * y_scale) / 2
    input_groups = (
        ('Column heights', 0, 10),
        ('Column holes', 10, 20),
        ('Current piece', 20, 27),
        ('Next piece', 27, 34),
    )
    group_starts = {start for _, start, _ in input_groups if start}

    #Height of one square (input)
    output_spacing = h / len(outputs)
    out_y_scale = max(2, int(output_spacing / 2))
    output_font = pygame.font.SysFont('comicsans', 10)
    
    
    for index, inp in enumerate(net.inputs):
        if index < 20:
            if inp >= 0.75:
                color = (0,255,0)
            elif inp >= 0.5:
                color = (150,255,0)
            elif inp >= 0.25:
                color = (255,255,150)
            else:
                color = (70,70,70)
            scaler = 7 + int(round(inp * 20)) * 2
        else:
            color = (0,255,0) if inp == 1 else (70,70,70)
            scaler = 0

        input_y = input_y_origin + y_scale * index
        if index in group_starts:
            pygame.draw.line(
                win,
                (160,160,160),
                (x_start_point, input_y - 2),
                (x_start_point + 50, input_y - 2),
            )

        pygame.draw.rect(win, color, [x_start_point, input_y, y_scale + scaler, y_scale])

    input_label_font = pygame.font.SysFont('comicsans', 11)
    for label_text, start, end in input_groups:
        label = input_label_font.render(label_text, 1, (255,255,255))
        label_y = input_y_origin + ((start + end) * y_scale / 2) - label.get_height() / 2
        win.blit(label, (x_start_point + 58, label_y))
    
    
    for index in range(len(outputs)):
        if index == selected_action:
            color = (0,255,0)
        else:
            color = (70,70,70)
         
        output_y = y_start_point + index * output_spacing
        pygame.draw.rect(win, color, [x_end_point, output_y, out_y_scale, out_y_scale])
        label = output_font.render(OUTPUT_ACTIONS[index], 1, (255,255,255))
        win.blit(label, (x_end_point + out_y_scale + 8, output_y + (out_y_scale - label.get_height()) / 2))
     
    
    

    
class AgentGame:
    def __init__(
        self,
        net,
        agent_number,
        window,
        log_game_results=False,
        piece_sequences=None,
        record_score=True,
    ):
        if piece_sequences is not None:
            piece_sequences = tuple(
                tuple(sequence) for sequence in piece_sequences
            )
            if not piece_sequences or any(
                not sequence for sequence in piece_sequences
            ):
                raise ValueError(
                    "Piece sequences must contain at least one piece."
                )
            if any(
                shape_index < 0 or shape_index >= len(shapes)
                for sequence in piece_sequences
                for shape_index in sequence
            ):
                raise ValueError("Piece sequence contains an invalid shape index.")

        self.net = net
        self.agent_number = agent_number
        self.window = window
        self.log_game_results = log_game_results
        self.piece_sequences = piece_sequences
        self.games_per_agent = (
            len(piece_sequences) if piece_sequences is not None
            else GAMES_PER_AGENT
        )
        self.record_score = record_score
        self.surface = pygame.Surface((s_width, s_height)) if window else None
        self.games_played = 0
        self.game_results = []
        self.finished = False
        self.paused = False
        self.reset_game()

    def reset_game(self):
        self.locked_positions = {}
        self.grid = create_grid(self.locked_positions)
        self.score = 0
        self.fitness_score = 0
        self.score_of_fallen_pieces = 0
        self.level = 0
        self.piece_sequence_index = 0
        self.pieces_placed = 0
        self.current_piece = self.create_next_piece()
        self.next_piece = self.create_next_piece()
        self.selected_placement_index = None
        self.start_time = time.time()
        self.game_over_elapsed = 0
        self.round_over = False
        if self.window:
            self.window.title = (
                f'Agent {self.agent_number} - Game '
                f'{self.games_played + 1}/{self.games_per_agent}'
            )

    def create_next_piece(self):
        if self.piece_sequences is None:
            return get_shape()

        sequence = self.piece_sequences[self.games_played]
        if self.piece_sequence_index < len(sequence):
            shape_index = sequence[self.piece_sequence_index]
            self.piece_sequence_index += 1
        else:
            # The final placed piece needs a preview, but no piece follows it.
            shape_index = sequence[0]
        return Piece(5, 0, shapes[shape_index])

    def finish_game(self):
        if self.round_over:
            return

        elapsed = time.time() - self.start_time
        final_grid = create_grid(self.locked_positions)
        self.game_results.append((
            elapsed,
            self.score_of_fallen_pieces,
            self.level,
            self.fitness_score,
            count_holes(final_grid),
            count_bumpiness(final_grid),
        ))
        self.games_played += 1
        self.round_over = True
        if self.log_game_results:
            print(
                f"Agent {self.agent_number}, game "
                f"{self.games_played}/{self.games_per_agent}: "
                f"score={self.score}, pieces={self.score_of_fallen_pieces}, "
                f"lines={self.level}"
            )

    def handle_key(self, key):
        if key == pygame.K_p:
            self.paused = not self.paused
            return
        if self.paused or self.round_over:
            return

        if key == pygame.K_r:
            self.finish_game()
        elif key == pygame.K_q:
            evolution.final_results()
        elif key == pygame.K_t:
            evolution.terminate = True

    def lock_current_piece(self):
        shape_pos = convert_shape_format(self.current_piece)
        for position in shape_pos:
            self.locked_positions[position] = self.current_piece.color

        self.score_of_fallen_pieces += 1
        self.score += PIECE_PLACEMENT_REWARD
        self.current_piece = self.next_piece
        self.next_piece = self.create_next_piece()

        self.grid = create_grid(self.locked_positions)
        cleared_score, cleared_lines = clear_rows(
            self.grid, self.locked_positions
        )
        self.score += cleared_score
        self.level += cleared_lines
        self.grid = create_grid(self.locked_positions)
        self.fitness_score += (
            PIECE_PLACEMENT_REWARD
            + cleared_score
            - HOLE_PENALTY * count_holes(self.grid)
            - BUMPINESS_PENALTY * count_bumpiness(self.grid)
        )
        self.pieces_placed += 1
        if (
            self.piece_sequences is not None
            and self.pieces_placed
            >= len(self.piece_sequences[self.games_played])
        ):
            self.finish_game()

    def select_placement(self):
        self.grid = create_grid(self.locked_positions)
        self.net.read_inputs(self.grid, self.current_piece, self.next_piece)
        self.net.layers[0].forward(self.net.inputs)
        self.net.layers[0].activation_ReLU(self.net.layers[0].output)
        self.net.layers[1].forward(self.net.layers[0].output)
        self.net.layers[1].activation_ReLU(self.net.layers[1].output)
        self.net.layers[2].forward(self.net.layers[1].output)
        outputs = self.net.get_outputs()
        if len(outputs) != OUTPUT_COUNT:
            raise ValueError(
                f"Expected {OUTPUT_COUNT} placement scores, got {len(outputs)}."
            )

        legal_placements = {}
        seen_rotations = set()
        for rotation_slot in range(ROTATION_COUNT):
            rotation = rotation_slot % len(self.current_piece.shape)
            rotation_format = tuple(self.current_piece.shape[rotation])
            if rotation_format in seen_rotations:
                continue
            seen_rotations.add(rotation_format)

            probe = Piece(
                self.current_piece.x,
                self.current_piece.y,
                self.current_piece.shape,
            )
            probe.rotation = rotation
            occupied_positions = convert_shape_format(probe)
            leftmost_column = min(x for x, _ in occupied_positions)

            for column in range(BOARD_WIDTH):
                candidate = Piece(
                    self.current_piece.x + column - leftmost_column,
                    self.current_piece.y,
                    self.current_piece.shape,
                )
                candidate.rotation = rotation
                if valid_space(candidate, self.grid):
                    action_index = rotation_slot * BOARD_WIDTH + column
                    legal_placements[action_index] = (
                        candidate.rotation,
                        candidate.x,
                    )

        if not legal_placements:
            return False

        self.selected_placement_index = select_action(
            outputs, legal_placements
        )
        self.current_piece.rotation, self.current_piece.x = legal_placements[
            self.selected_placement_index
        ]
        return True

    def step(self, elapsed_ms):
        if self.finished:
            return

        if self.round_over:
            self.game_over_elapsed += elapsed_ms
            if self.surface:
                self.surface.fill((0, 0, 0))
                draw_text_middle('Game over', 42, (255, 255, 255), self.surface)
                result = pygame.font.SysFont('comicsans', 22).render(
                    f'Agent {self.agent_number} - game '
                    f'{self.games_played}/{self.games_per_agent}: '
                    f'{self.score} points',
                    1,
                    (255, 255, 255),
                )
                self.surface.blit(
                    result,
                    (s_width / 2 - result.get_width() / 2, s_height / 2 + 50),
                )
            if self.game_over_elapsed >= 700:
                if self.games_played == self.games_per_agent:
                    averages = [
                        sum(result[index] for result in self.game_results)
                        / self.games_per_agent
                        for index in range(4)
                    ]
                    averages.append(
                        sum(result[4] for result in self.game_results)
                        / self.games_per_agent
                    )
                    averages.append(
                        sum(result[5] for result in self.game_results)
                        / self.games_per_agent
                    )
                    if self.record_score:
                        self.net.save_score(*averages)
                    self.finished = True
                else:
                    self.reset_game()
            return

        if self.paused:
            if self.surface:
                self.surface.fill((0, 0, 0))
                draw_text_middle(
                    'Paused (P to resume)', 32, (255, 255, 255), self.surface
                )
            return

        if not self.select_placement():
            self.finish_game()
            return

        self.grid = create_grid(self.locked_positions)
        while valid_space(self.current_piece, self.grid):
            self.current_piece.y += 1
        self.current_piece.y -= 1
        self.lock_current_piece()
        if self.round_over:
            return
        if check_lost(self.locked_positions):
            self.finish_game()
            return

        self.grid = create_grid(self.locked_positions)
        shape_pos = convert_shape_format(self.current_piece)
        for x, y in shape_pos:
            if y > -1:
                self.grid[y][x] = self.current_piece.color

        if self.surface:
            self.surface.fill((0, 0, 0))
            draw_window(self.surface, self.grid)
            draw_score(self.score, self.surface)
            draw_shape_preview(
                self.current_piece, 'Current Shape', self.surface, 260
            )
            draw_next_shape(self.next_piece, self.surface)
            draw_neural_net(
                self.surface,
                self.grid,
                self.net,
                self.selected_placement_index,
            )


def validate_agents(agents, piece_sequences):
    games = [
        AgentGame(
            agent,
            agent_number,
            None,
            piece_sequences=piece_sequences,
            record_score=False,
        )
        for agent_number, agent in enumerate(agents, start=1)
    ]

    while any(not game.finished for game in games):
        for game in games:
            game.step(SIMULATION_STEP_MS)

    return [
        (
            game.net,
            sum(result[3] for result in game.game_results)
            / game.games_per_agent,
        )
        for game in games
    ]


def run_training(
    display_mode, log_game_results=False, seed=None, plot_headless=False
):
    global evolution

    training_rng = random.Random(seed)
    validation_rng = random.Random(None if seed is None else seed + 1)
    validation_sequences = generate_piece_sequences(
        GAMES_PER_AGENT, PIECES_PER_GAME, validation_rng
    )

    visible_agent_count = {
        'headless': 0,
        'one': 1,
        'all': AGENTS_PER_BATCH,
    }[display_mode]
    has_display = visible_agent_count > 0
    if has_display:
        pygame.init()

    evolution = EvolutionAlgorithm()
    evolution.number_of_agents = NUMBER_OF_AGENTS_IN_GENERATION
    evolution.number_of_generations = NUMBER_OF_GENERATIONS
    evolution.populate_list_of_neural_nets()

    plot_enabled = has_display or plot_headless
    plot_queue = None
    plot_process = None
    plot_position = None
    if plot_enabled:
        import multiprocessing

        plot_context = multiprocessing.get_context('spawn')
        plot_queue = plot_context.Queue()

    if has_display:
        desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
        columns = 5 if display_mode == 'all' else 1
        rows = (visible_agent_count + columns - 1) // columns
        gap = 12
        chart_width = 650
        chart_side_by_side = desktop_width >= (
            columns * s_width
            + (columns - 1) * gap
            + gap
            + chart_width
            + 20
        )
        available_game_width = desktop_width - 20
        if chart_side_by_side:
            available_game_width -= chart_width + gap
        window_width = min(
            s_width,
            max(1, (available_game_width - gap * (columns - 1)) // columns),
        )
        window_height = min(
            s_height,
            max(1, (desktop_height - 60 - gap * (rows - 1)) // rows),
        )
        grid_width = columns * window_width + (columns - 1) * gap
        grid_height = rows * window_height + (rows - 1) * gap
        start_x = max(0, (desktop_width - grid_width) // 2)
        start_y = max(0, (desktop_height - grid_height) // 2)
        if chart_side_by_side:
            start_x = max(10, (available_game_width - grid_width) // 2 + 10)
            chart_x = start_x + grid_width + gap
            chart_y = max(0, (desktop_height - 500) // 2)
            plot_position = (chart_x, chart_y)

        frame_clock = pygame.time.Clock()
    else:
        columns = 0

    if plot_enabled:
        plot_process = plot_context.Process(
            target=show_training_plot,
            args=(plot_queue, plot_position),
            daemon=True,
        )
        plot_process.start()

    for generation_index in range(evolution.number_of_generations):
        print(f"\n---------- Current generation: {generation_index + 1} -----------\n")
        training_sequences = generate_piece_sequences(
            GAMES_PER_AGENT, PIECES_PER_GAME, training_rng
        )
        reported_agent_ids = set()

        for batch_start in range(0, evolution.number_of_agents, AGENTS_PER_BATCH):
            batch_nets = evolution.list_of_neural_nets[
                batch_start:batch_start + AGENTS_PER_BATCH
            ]
            windows = []
            games = []
            games_by_window = {}

            for batch_index, net in enumerate(batch_nets):
                agent_number = batch_start + batch_index + 1
                window = None
                renderer = None
                texture = None
                if batch_index < visible_agent_count:
                    slot = batch_index
                    position = (
                        start_x + (slot % columns) * (window_width + gap),
                        start_y + (slot // columns) * (window_height + gap),
                    )
                    window = Window(
                        f'Agent {agent_number} - Game 1/{GAMES_PER_AGENT}',
                        size=(window_width, window_height),
                        position=position,
                    )
                    renderer = Renderer(window)

                game = AgentGame(
                    net,
                    agent_number,
                    window,
                    log_game_results=log_game_results,
                    piece_sequences=training_sequences,
                )
                if renderer:
                    texture = Texture.from_surface(renderer, game.surface)
                    windows.append(window)
                    games_by_window[window.id] = game
                games.append((game, renderer, texture))

            while (
                not evolution.terminate
                and any(not game.finished for game, _, _ in games)
            ):
                if has_display:
                    frame_clock.tick(60)
                    elapsed_ms = SIMULATION_STEP_MS
                    for event in pygame.event.get():
                        if event.type in (
                            pygame.QUIT,
                            getattr(pygame, 'WINDOWCLOSE', -1),
                        ):
                            evolution.terminate = True
                            break
                        if event.type == pygame.KEYDOWN:
                            window_id = getattr(
                                event, 'window', getattr(event, 'windowID', None)
                            )
                            game = games_by_window.get(window_id)
                            if game is not None:
                                game.handle_key(event.key)
                else:
                    elapsed_ms = SIMULATION_STEP_MS

                if evolution.terminate:
                    break

                for game, renderer, texture in games:
                    game.step(elapsed_ms)
                    agent_id = id(game.net)
                    if (
                        plot_queue is not None
                        and game.net.evaluated
                        and agent_id not in reported_agent_ids
                    ):
                        reported_agent_ids.add(agent_id)
                        evaluated_scores = evaluated_agent_scores(
                            evolution.list_of_neural_nets
                        )
                        plot_queue.put((
                            generation_index + 1,
                            evaluated_scores,
                        ))
                    if renderer:
                        texture.update(game.surface)
                        renderer.clear()
                        renderer.blit(
                            texture,
                            pygame.Rect(0, 0, window_width, window_height),
                        )
                        renderer.present()

            for window in windows:
                window.destroy()
            windows.clear()
            games_by_window.clear()
            games.clear()

            if evolution.terminate:
                break

            for net in batch_nets:
                print(
                    f"Agent average fitness over {GAMES_PER_AGENT} games: "
                    f"{net.score:.1f} "
                    f"(pieces: {net.piece_score:.1f}, lines: {net.level_score:.1f})"
                )

        if evolution.terminate:
            break

        agent_scores = [agent.score for agent in evolution.list_of_neural_nets]
        average_score = sum(agent_scores) / len(agent_scores)
        print(
            f"\n\nGeneration {generation_index + 1} average fitness: "
            f"{average_score:.2f} across {len(agent_scores)} agents "
            f"({GAMES_PER_AGENT} games per agent)"
        )

        best_training_agents = sorted(
            evolution.list_of_neural_nets,
            key=lambda agent: agent.score,
            reverse=True,
        )[:min(VALIDATION_AGENT_COUNT, len(evolution.list_of_neural_nets))]
        validation_results = validate_agents(
            best_training_agents, validation_sequences
        )
        print(
            f"Fitness validation on {GAMES_PER_AGENT} separate piece sequences "
            f"(top {len(validation_results)} training agents):"
        )
        for rank, (agent, validation_score) in enumerate(
            validation_results, start=1
        ):
            print(
                f"  Candidate {rank}: training fitness={agent.score:.1f}, "
                f"validation fitness={validation_score:.1f}"
            )

        evolution.save_last_generation()
        evolution.choose_the_best_agent()
        evolution.crossover()
        evolution.mutate()

    evolution.final_results()
    if has_display:
        pygame.quit()
    if plot_queue is not None:
        if plot_process.is_alive():
            plot_queue.put(None)
            plot_process.join()
        plot_queue.cancel_join_thread()
        plot_queue.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--display-mode',
        choices=('headless', 'one', 'all'),
        default='all',
        help='render no agents, one agent per batch, or all ten agents',
    )
    parser.add_argument(
        '--log-games',
        action='store_true',
        help='print each agent game result (disabled by default)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='seed training and held-out validation piece sequences',
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='show the average-score plot in headless mode',
    )
    arguments = parser.parse_args()
    run_training(
        arguments.display_mode,
        log_game_results=arguments.log_games,
        seed=arguments.seed,
        plot_headless=arguments.plot,
    )

