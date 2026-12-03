"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key, LINES)
from constants import *
import numpy as np
import time
import math
import traceback

MAX_SEARCH_DEPTH = 1 # not determined yet, set to 1 for debugging purposes
TRANSPOSITION_TABLE = {} # key : CacheEntry
WIN_SCORE = 10000 # higher value than max value that the evaluation function would return 
LINE_WEIGHTS = (0, 1, 10, 100, 0)
THREAT_WIN = 2000 
FORK = 1000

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
        self.live_lines = None  
        self.cell_value = None

    class CacheEntry():
        def __init__(self, depth, bound, best_score, best_move):
            """Groups all the information needed when storing an explored state of the game
            into the transposition table of a round."""
            self.depth = depth
            self.bound = bound
            self.best_score = best_score
            self.best_move = best_move

    def print_transposition_table(self): #debugging purposes
        for key, value in TRANSPOSITION_TABLE.items():
            #depth, bound, best_score, best_move = value
            print(f"key : depth {value.depth}, bound {value.bound}, best score {value.best_score}, best move {value.best_move}")

    def after(self, board, reserves, player, move):
        """Function as defined for the greedy agent.
        Return the position after `player` plays `move`. The original arrays are not changed.

        Takes:   board, reserves - the position before the move.
                player          - the player who moves, 1 or 2.
                move            - a legal Move for that player.
        Returns: (board, reserves), new arrays with the move played.
        """
        b, r = copy_state(board, reserves)
        execute_move(b, r, player, move)
        return b, r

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

        assert self.live_lines is not None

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

        # Reward control of strategically valuable squares.
        assert self.cell_value is not None
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if own[r][c] == player:
                    score += 3 * self.cell_value[r][c]
                elif own[r][c] == opponent:
                    score -= 3 * self.cell_value[r][c]

        return score

    def guess(self, move, board, own, opp, best_move, win_squares, block_squares, threat_squares):
        """This gives a move a quick score, which allows us to sort the moves,
        from highest score to lowest. A high score means that it should be looked at sooner,
        as it is more promising. It checks where the piece comes from and where it
        can go. Winning moves are first. Then, the next ones are the moves that block the
        opponent's 3-in-a-line, and then moves that turn 2-in-a-line into a 3. To break a tie,
        must look at how "good" the square is, the piece size and whether or not it
        covers or uncovers an opponent's piece.
        """
        if move == best_move:
            return 1_000_000    # best move from last time goes 1st
        r, c = move.dest
        assert self.cell_value is not None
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
        assert self.live_lines is not None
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
        threat and gives those moves a big bonus.
        """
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

    def alphabeta(self, board, reserves, player, opponent, alpha, beta, max_turn, max_depth, deadline, depth=0):
        """Searches max_depth levels in the search tree with alpha-beta pruning and scores the leaves
        with evaluate().
        A new search tree everytime it is the student agent's turn to play. A transposition table
        stores the value, depth, bound type (exact, lower, upper), and best move per state hash.
        The stored best move is then tried first the next time that state comes up, which improves
        move ordering and optimizes performance.

        Note : Iterative deepening approach, so the max_depth of the search is provided when alphabeta
        is called from best_move() when it is the player's turn.
        """
        try:
            if time.perf_counter() >= deadline:
                raise SearchTimeout
            
            w = check_winner(board, last_mover=opponent if max_turn else player)
            if w == opponent:
                return -WIN_SCORE + depth # prefers win that happens later
            elif w == player:
                return WIN_SCORE - depth  # prefers win that happens sooner

            mover = player if max_turn else opponent
            # TODO : order the moves returned in get_valid_moves to begin with the most promising ones?
            
            moves = get_valid_moves(board, reserves, mover)
            if not moves:
                if ALLOW_MOVES:
                    # The player whose turn it is has no legal move and loses.
                    return -WIN_SCORE + depth if max_turn else WIN_SCORE - depth
            
                if not get_valid_moves(board, reserves, 3 - mover):
                    # Neither player can place a piece: draw.
                    return 0
            
                            # Only this player is stuck: pass to the other player.
                return self.alphabeta(board, reserves, player, opponent, alpha, beta, not max_turn, max_depth, deadline, depth + 1)

            if depth >= max_depth:
                return self.evaluate(board, reserves, player, mover)  # heuristic estimate
            
            orig_alpha, orig_beta = alpha, beta
            cur_state_key = state_key(board, reserves, mover)
            cached_val = TRANSPOSITION_TABLE.get(cur_state_key)

            if cached_val and cached_val.depth >= max_depth - depth:    # only trust results searched at least as deep
                if cached_val.bound == "EXACT": # no need to search
                    return cached_val.best_score
                elif cached_val.bound == "LOWER": # check if we have found better value for alpha
                    alpha = max(alpha, cached_val.best_score)
                elif cached_val.bound == "UPPER": # check if we have found lower value for beta
                    beta = min(beta, cached_val.best_score)

                if alpha >= beta:
                    return cached_val.best_score

            best = -math.inf if max_turn else math.inf
            best_move = None

            moves = self.order_moves(board, reserves, mover, moves)

            # TODO : order the moves returned in get_valid_moves to begin with the most promising ones?
            for mv in moves:
                b, r = self.after(board, reserves, mover, mv)
                mv_score = self.alphabeta(b, r, player, opponent, alpha, beta, not max_turn, max_depth, deadline, depth + 1)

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

            if best <= orig_alpha: # true value is at most this
                bound = "UPPER"
            elif best >= orig_beta: # true value at least this
                bound = "LOWER"
            else:
                bound = "EXACT" # value is within alpha and beta range

            # label="Max" if max_turn else "Min"
            # print(f"{label} move has been added to cache with alpha={alpha} and beta={beta}", end=" ")
            # print(best_move)
            TRANSPOSITION_TABLE[cur_state_key] = self.CacheEntry(max_depth - depth, bound, best, best_move)
            return best

        except SearchTimeout:
            raise
        except BaseException:
            traceback.print_exc()
            raise

    def best_move(self, board, reserves, player, opponent, max_depth, deadline):
        """Return the best move to play according to alpha beta search, provided a maximum search depth
        in the search tree.
        """
        best_val, best_move = -math.inf, None
        alpha, beta = -math.inf, math.inf
        moves = self.order_moves(board, reserves, player, get_valid_moves(board, reserves, player))
        for move in moves:
            if time.perf_counter() >= deadline:
                raise SearchTimeout
            
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            val = self.alphabeta(b, r, player, opponent, alpha, beta, False, max_depth, deadline, 1)

            if val > best_val:
                best_val, best_move = val, move
            alpha = max(alpha, best_val)   # keep updating alpha at the root too
        return best_move

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        margin = 0.4
        deadline = start + STEP_TIME_LIMIT - margin

        best_move = random_move(board, reserves, player)

        # Iterative depth search
        depth_limit = 1

        while time.perf_counter() < deadline:
            try:
                if self.live_lines is None:
                    self._setup(board)

                TRANSPOSITION_TABLE.clear()
                result = self.best_move(board, reserves, player, opponent, depth_limit, deadline)

                if time.perf_counter() >= deadline:
                    break

                if result is None:
                    break

                best_move = result
                depth_limit += 1
            except SearchTimeout:
                break
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        #print("depth =", depth_limit - 1)
        #print("Total elapsed time =", time.perf_counter() - start)

        return best_move
        