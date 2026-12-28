from collections import defaultdict
import random
import chess
from stockfish import Stockfish
from lc0_client import Lc0Client


stockfish = Stockfish(path="./Stockfish/src/stockfish")
stockfish.set_depth(10)

lc0 = Lc0Client(lc0_path='./lc0/build/lc0', weights_path='./lc0/build/t1-512x15x8h-distilled-swa-3395000.pb.gz')
lc0.start_engine()


def check_game_status(board):
    if board.is_checkmate():
        print()
        if board.turn == chess.WHITE:
            print("Game over: Checkmate: Black won!")
        else:
            print("Game over: Checkmate: White won!")
        return True
    if board.is_stalemate():
        print("Game over: Stalemate")
        return True
    if board.is_insufficient_material():
        print("Game over: Insufficient material")
        return True
    if board.is_seventyfive_moves():
        print("Game over: Seventy-five move rule")
        return True
    if board.is_fivefold_repetition():
        print("Game over: Fivefold repetition")
        return True
    if board.can_claim_fifty_moves():
        print("Game over: Fifty-move rule")
        return True
    if board.can_claim_threefold_repetition():
        print("Game over: Threefold repetition")
        return True
    return False

def play_move(agent, board, moves):
    agent.set_fen_position(board.fen())
    move = agent.get_best_move()
    board.push_uci(move)
    moves.append(move)

def get_agent(turn, agent0, agent1):
    if turn == 0:
        return agent0
    return agent1

if __name__ == "__main__":
    wins = defaultdict(int)
    names = {stockfish: 'stockfish', lc0: 'lc0'}

    # Both engines play almost the same moves every time, so each pair of games starts
    # from its own random opening, and the engines swap colours for the second game.
    random_opening_plies = 2
    games = 10
    verbose = False

    for i in range(games):
        if i % 2 == 0:
            opening = chess.Board()
            for _ in range(random_opening_plies):
                opening.push(random.choice(list(opening.legal_moves)))
            agent0, agent1 = stockfish, lc0
        else:
            agent0, agent1 = lc0, stockfish
        board = opening.copy()
        moves = [move.uci() for move in board.move_stack]
        turn = 0

        while True:
            agent = get_agent(turn, agent0, agent1)
            play_move(agent, board, moves)

            if verbose:
                print(board.fen())

            if check_game_status(board):
                break

            turn = 1 - turn
        
        print(board)
        print('\n')

        if board.is_checkmate():
            if board.turn:
                wins[names[agent1]] += 1
            else:
                wins[names[agent0]] += 1
        else:
            wins['neither'] += 1
    
    print(wins)

lc0.stop_engine()
exit(0)