import importlib.util
from collections import deque
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'river', Path(__file__).with_name('river-crossing-puzzle.py'))
river = importlib.util.module_from_spec(spec)
spec.loader.exec_module(river)
State = river.State

EVERYONE = {'AH', 'AW', 'BH', 'BW', 'CH', 'CW', 'boat'}


def test_crossing_and_returning_is_not_a_solution():
    start = State(EVERYONE, set())
    there = next(s for s in start.next_states() if s.destination == {'boat', 'AH', 'AW'})
    back = next(s for s in there.next_states() if s.source == EVERYONE)
    assert back == start
    assert not back.is_terminal_state()


def test_source_bank_keeps_its_label():
    start = State(EVERYONE, set())
    for s in start.next_states():
        assert 'boat' in s.destination
        for t in s.next_states():
            assert 'boat' in t.source


def test_bfs_needs_eleven_crossings():
    # Three jealous couples, a two-seat boat: the shortest solution is 11 crossings.
    start = State(EVERYONE, set())
    queue, depth = deque([start]), {start: 0}
    while queue:
        state = queue.popleft()
        if state.is_terminal_state():
            break
        for nxt in state.next_states():
            if nxt.is_valid() and nxt not in depth:
                depth[nxt] = depth[state] + 1
                queue.append(nxt)
    assert state.is_terminal_state()
    assert depth[state] == 11
