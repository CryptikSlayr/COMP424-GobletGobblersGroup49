"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from constants import *
import numpy as np
import time
import math

C = math.sqrt(2)

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.MCTS = None

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        # first ply, need to initialize tree
        if self.MCTS == None:
            self.MCTS = Node(self.MCTS, board, reserves, player)
            
        return random_move(board, reserves, player)

    def ucb(exploitation_i, visits_to_parent, visits_to_i):
        """Returns upper bound of a confidence interval for node i.
        """
        return (exploitation_i + (C * math.sqrt(math.log(visits_to_parent)/visits_to_i)))

class Node:
    def __init__(self, board, reserves, player, parent=None, action=None):
        """ Set up a node of the search graph for a state.
        """
        self.state = board
        self.parent = parent
        self.action = action
        self.children = []
        #self.untried_actions = get_valid_moves(board, reserves, player)
        self.win = 0 # try to keep as integers & fractions to avoid floating point issues
        self.visits = 0
