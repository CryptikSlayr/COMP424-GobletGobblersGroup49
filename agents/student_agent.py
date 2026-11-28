"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time
import math 

LINE_WEIGHTS = (0, 1, 10, 100, 0)
THREAT_WIN = 2000 
FORK = 1000

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.live_lines = None  
        self.cell_value = None

    def _setup(self, board):
        """This runs one time per game. It saves information that remains 
        constant, because the obstacle always stays in the same position. 
            -live_lines: the lines that don't touch the obstacle 
            -cell_value: how many live lines go through each square, note that
                        the higher this value is, the better the square.
        """
        owners, _ = top_view(board)
        self.live_lines = [line for line in LINES[WIN_LENGTH]
                            if all(owners[r,c] != OBSTACLE for r,c in line)]
        self.cell_value = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        for line in self.live_lines:
            for r,c in line:
                self.cell_value[r][c] += 1

    def evaluate(self, board, reserves, player, to_move):
        """This gives a score for how good this board is for the player. 
        A positive score is good for the player, whereas a negative score is 
        good for the opponent (bad for the player).

        For each line that can still be won, we verify if each player can still complete
        it. Recall that a player can only complete a line if every square in it is theirs or 
        has a larger piece in their reserve or on the board that can cover a smaller piece along the line. 
        This could give 1, 10, 100 points for 1, 2, 3 pieces that are already on the line. 
        If they cannot do so, then 0 points for this line. 

        A threat consists of a line where a player already has 3 pieces on the line, and can
        add a fourth one to fill in the line. Whoever moves next determines how dangerous/risky
        it is. Furthermore, if the player with the threat has next move, then they can win right away,
        whereas if the player that doesn't have the next move has 2 or more threats, then the other player
        can only block one of them. 

        Some notes: this does not check for wins/losses. So must check those
        before calling this function. Scores stay between the -3000 to 3000 range,
        so must have WIN_SCORE be bigger.  
        """
        if self.live_lines is None:
            self._setup(board)
        owners, sizes = top_view(board)
        own = owners.tolist()
        opponent = 3 - player
        size = sizes.tolist()
        playerMax = self._largest_available(reserves, own, size, player)
        opponentMax = self._largest_available(reserves, own, size, opponent)
        score = 0
        myThreats = opponentThreats = 0
        for line in self.live_lines:
            mine = self._line_count(line, own, size, player, playerMax)
            theirs = self._line_count(line, own, size, opponent, opponentMax)
            if mine >= 0:
                score += LINE_WEIGHTS[mine]
                if mine == 3: 
                    myThreats += 1
            if theirs >= 0:
                score -= LINE_WEIGHTS[theirs]
                if theirs == 3:
                    opponentThreats += 1
        if to_move == player:
            if myThreats > 0:
                score += THREAT_WIN
            elif opponentThreats >= 2:
                score -= FORK
        else:
            if opponentThreats > 0:
                score -= THREAT_WIN
            elif myThreats >= 2:
                score += FORK
        return score


    def guess(self, move, board, own, opp, best_move, win_squares, block_squares, threat_squares):
        """This gives a move a quick score, which allows us to sort the moves,
        from highest score to lowest. A high score means that it should be looked at sooner,
        as it is more promising. It checks where the piece comes from and where it
        can go. Winning moves are first. Then, the next ones are the moves that block the
        opponent's 3-in-a-line, and then moves that turn 2-in-a-line into a 3. To break a tie,
        must look at how "good" the square is, the piece size and whether or not it
        covers or uncovers an opponent's piece."""
        if move == best_move:
            return 1_000_000    # best move from last time goes 1st
        r, c = move.dest
        if (r, c) in win_squares:
            return 100_000
        s = self.cell_value[r][c] * 10 + move.size  
        if (r, c) in block_squares:
            s += 10_000
        if (r, c) in threat_squares:
            s += 1_000
        if own[r][c] == opp:
            s += 50
        if move.src is not None:
            sr, sc = move.src
            # Check what's beneath the piece we lift, the first piece found
            # is what gets discovered/uncovered. 
            for k in range(move.size -1, -1, -1):
                if board[sr, sc, k] != EMPTY:
                    if board[sr, sc, k] == opp:
                        s -= 100
                    break
        return s

    def _largest_available(self, reserves, own, size, player):
        """The size of the largest piece player can place somewhere on 
        the board (from the reserve or one of player's top pieces that is already
        on the board). Returns -1 if player has no pieces available."""
        largest = -1
        for s in (LARGE, MEDIUM, SMALL):
            if reserves[player, s] > 0:
                largest = s
                break
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if size[r][c] > largest and own[r][c] == player:
                    largest = size[r][c]
        return largest

    def _line_count(self, line, own, size, player, playerMax):
        """Check if the player can still complete the line, by looking at 
        how many pieces the player already has on the line. If the player
        can't complete the line, returns -1. """
        count = 0
        for r, c in line:
            if own[r][c] == player:
                count += 1
            elif size[r][c] >= playerMax:
                return -1
        return count

    def _open_lines(self, own, size, player, playerMax, n):
        """Return the lines which have exactly n pieces placed by the player
        and that can still complete the line."""
        return [line for line in self.live_lines if self._line_count(line, own, size, player, playerMax) == n] 

    def _squares(self, lines, own, skip_player=None):
        """Return the set of squares on these lines, skipping the squares whose top piece already belongs to skip_player."""
        squares = set()
        for line in lines:
            for r, c in line:
                if own[r][c] != skip_player:
                    squares.add((r,c))
        return squares

    def order_moves(self, board, reserves, mover, moves, best_move=None):
        """Returns the sorted moves, the most promising one coming first. 
        It locates the squares that win, block the opponent's threat or builds a new
        threat and gives those moves a big bonus."""
        if self.live_lines is None:
            self._setup(board)
        owners, sizes = top_view(board)
        own = owners.tolist()
        size = sizes.tolist()
        opp = 3 - mover
        moverMax = self._largest_available(reserves, own, size, mover)
        oppMax = self._largest_available(reserves, own, size, opp)
        win_squares = self._squares(self._open_lines(own, size, mover, moverMax, 3), own, mover)
        block_squares = self._squares(self._open_lines(own, size, opp, oppMax, 3), own)
        threat_squares = self._squares(self._open_lines(own, size, mover, moverMax, 2), own, mover)
        return sorted(moves, key=lambda move: self.guess(move, board, own, opp, best_move, win_squares, block_squares, threat_squares), reverse=True)

    def step(self, board, reserves, player, opponent):
        """
        Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        if self.live_lines is None:
            self._setup(board)
        moves = self.order_moves(board, reserves, player, get_valid_moves(board, reserves, player))
        best_move, best_score = None, -math.inf
        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            w = check_winner(b, player)
            if w == player:
                return move
            if w == opponent:
                continue
            score = self.evaluate(b, r, player, opponent)
            if score > best_score:
                best_move, best_score = move, score
        return best_move if best_move is not None else moves[0]
