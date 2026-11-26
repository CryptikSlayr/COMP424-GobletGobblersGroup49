"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from agents.greedy_agent import after # not allowed to import
from constants import *
import numpy as np
import time
import math
import traceback, random

# C = math.sqrt(2)
MAX_SEARCH_DEPTH = 1 # not determined yet, set to 1 for debugging purposes
TRANSPOSITION_TABLE = {} # key : CacheEntry
WIN_SCORE = 10000 # higher value than max value that the evaluation function would return 
#SEARCH_TIME_LIMIT = 1 # 1 second to apply alpha beta searching for potential moves

class SearchTimeout(Exception):
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.counter = 0 # debug purposes
        # self.MCTS = None

    class CacheEntry():
        def __init__(self, depth, bound, best_score, best_move):
            self.depth = depth
            self.bound = bound
            self.best_score = best_score
            self.best_move = best_move

    # TODO : evaluation function
    def evaluate(self, board):
        return random.randint(-10, 10)

    def alphabeta(self, board, reserves, player, opponent, alpha, beta, max_turn, depth=0):
        w = check_winner(board, last_mover=opponent if max_turn else player)
        if w == opponent:
            return -WIN_SCORE + depth # prefers win that happens later
        elif w == player:
            return WIN_SCORE - depth  # prefers win that happens sooner
        
        if depth == MAX_SEARCH_DEPTH:
            return self.evaluate(board)         # heuristic estimate

        orig_alpha, orig_beta = alpha, beta
        cur_state_key = state_key(board, reserves, player if max_turn else opponent)
        cached_val = TRANSPOSITION_TABLE.get(cur_state_key)

        if cached_val and cached_val.depth >= depth:    # only trust results searched at least as deep
            if cached_val.bound == "EXACT": # no need to search
                return cached_val.best_score
            elif cached_val.bound == "LOWER": # check if we have found better value for alpha
                alpha = max(alpha, cached_val.score)
            elif cached_val.bound == "UPPER": # check if we have found lower value for beta
                beta = min(beta, cached_val.score)
            if alpha >= beta:
                return cached_val.best_score

        best = -math.inf if max_turn else math.inf
        best_move = None
        mover = player if max_turn else opponent
        # TODO : order the moves returned in get_valid_moves to begin with the most promising ones?
        for mv in get_valid_moves(board, reserves, player):
            b, r = after(board, reserves, mover, mv)
            mv_score = self.alphabeta(b, r, player, opponent, alpha, beta, not max_turn, depth + 1)

            if max_turn:
                if mv_score > best:
                    best, best_move = mv_score, mv
                alpha = max(alpha, best)
            else:
                if mv_score < best:
                    best, best_move = mv_score, mv
                beta = min(beta, best)

            if alpha >= beta:
                break                      # prune

        if max_turn:
            if best <= orig_alpha: # true value is at most this
                bound = "UPPER"
            elif best >= beta: # true value at least this
                bound = "LOWER"
            else:
                bound = "EXACT" # value is within alpha and beta range
        else:
            if best >= orig_beta: # every child scored at or above the original beta, not good enough for min
                bound = "LOWER"
            elif best <= alpha: # true value is at most this, max would not allow this move
                bound = "UPPER"
            else:
                bound = "EXACT"

        #print(path.pop())
        label="Max" if max_turn else "Min"
        print(f"{label} move has been added to cache with alpha={alpha} and beta={beta}", end=" ")
        print(best_move)
        TRANSPOSITION_TABLE[cur_state_key] = self.CacheEntry(depth+1, bound, best, best_move)
        return best

    def best_move(self, board, reserves, player, opponent, depth, deadline):
        best_val, best_action = -math.inf, None
        alpha, beta = -math.inf, math.inf
        for mv in get_valid_moves(board, reserves, player):
            val = self.alphabeta(board, reserves, player, opponent, alpha, beta, True)
            if val > best_val:
                best_val, best_action = val, mv
            alpha = max(alpha, best_val)   # keep updating alpha at the root too
            print(val)
        return best_action

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        margin = 0.2
        deadline = start + STEP_TIME_LIMIT - margin

        best_move = random_move(board, reserves, player)

        # Iterative depth search
        depth = 1

        while time.perf_counter() < deadline:
            try:
                result = self.best_move(board, reserves, player, opponent, depth, deadline)
                if result is None:
                    break
                best_move = result
                depth += 1
            except SearchTimeout:
                break
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        # first ply, need to initialize tree
        # if self.MCTS == None:
        #     self.MCTS = Node(self.MCTS, board, reserves, player)
        print("depth =", depth - 1)
        print("Total elapsed time =", time.perf_counter() - start)

        return best_move
        
    # def ucb(exploitation_i, visits_to_parent, visits_to_i):
    #     """Returns upper bound of a confidence interval for node i.
    #     """
    #     return (exploitation_i + (C * math.sqrt(math.log(visits_to_parent)/visits_to_i)))

# class Node:
#     def __init__(self, board, reserves, player, parent=None, action=None):
#         """ Set up a node of the search graph for a state.
#         """
#         self.state = board
#         self.parent = parent
#         self.action = action
#         self.children = []
#         #self.untried_actions = get_valid_moves(board, reserves, player)
#         self.win = 0 # try to keep as integers & fractions to avoid floating point issues
#         self.visits = 0
