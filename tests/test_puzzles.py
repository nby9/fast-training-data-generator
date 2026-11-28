"""Tests for --blanks: turning completed grids into puzzles."""

import io
import json
import sys

import numpy as np
import pytest

import fast_sudoku_generator as fsg
from fast_sudoku_generator.cli import main
from fast_sudoku_generator.puzzles import mask_cells, mask_rng
from tests.sudoku_checks import is_valid_grid


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


def run(monkeypatch, *args, terminal=False):
    stdout = FakeTerminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    code = main(["generate", *map(str, args)])
    return code, stdout.getvalue()


def assert_puzzles_of(puzzles, solutions, blanks):
    """Every puzzle has exactly `blanks` zeros and agrees with its solution elsewhere."""
    puzzles, solutions = np.asarray(puzzles), np.asarray(solutions)
    assert puzzles.shape == solutions.shape
    assert ((puzzles == 0).sum(axis=1) == blanks).all()
    kept = puzzles != 0
    assert np.array_equal(puzzles[kept], solutions[kept])
    assert all(is_valid_grid(grid) for grid in solutions)


@pytest.mark.parametrize("blanks", [1, 30, 45, 64, 80])
def test_mask_cells_blanks_exactly_k_cells(small_cache, blanks):
    grids = np.load(small_cache)
    assert_puzzles_of(mask_cells(grids, blanks, mask_rng(0)), grids, blanks)


def test_mask_cells_does_not_change_its_input(small_cache):
    grids = np.load(small_cache)
    before = grids.copy()
    mask_cells(grids, 40, mask_rng(0))
    assert np.array_equal(grids, before)


def test_zero_and_all_blanks(small_cache):
    grids = np.load(small_cache)
    assert np.array_equal(mask_cells(grids, 0, mask_rng(0)), grids)
    assert not mask_cells(grids, 81, mask_rng(0)).any()


@pytest.mark.parametrize("blanks", [-1, 82])
def test_mask_cells_rejects_out_of_range(small_cache, blanks):
    with pytest.raises(ValueError):
        mask_cells(np.load(small_cache), blanks, mask_rng(0))


def test_masking_in_pieces_matches_one_call(small_cache):
    grids = np.load(small_cache)
    whole = mask_cells(grids, 40, mask_rng(7))
    rng = mask_rng(7)
    pieces = np.concatenate([mask_cells(grids[:13], 40, rng), mask_cells(grids[13:], 40, rng)])
    assert np.array_equal(whole, pieces)


def test_blank_positions_vary_between_grids(small_cache):
    puzzles = mask_cells(np.load(small_cache), 40, mask_rng(1))
    patterns = {tuple(row == 0) for row in puzzles}
    assert len(patterns) == len(puzzles)


@pytest.mark.parametrize("method", ["backtracking", "vectorized"])
def test_api_puzzles_keep_the_same_solutions(small_cache, method):
    kwargs = {"grid_file": small_cache} if method == "vectorized" else {}
    solutions = fsg.generate_grids(30, method=method, seed=5, **kwargs)
    puzzles = fsg.generate_grids(30, method=method, seed=5, blanks=45, **kwargs)
    assert_puzzles_of(puzzles, solutions, 45)


def test_api_puzzles_are_reproducible():
    a = fsg.generate_grids(10, seed=3, blanks=50)
    assert np.array_equal(a, fsg.generate_grids(10, seed=3, blanks=50))
    assert not np.array_equal(a, fsg.generate_grids(10, seed=4, blanks=50))


@pytest.mark.parametrize("blanks", [-1, 82])
def test_api_rejects_out_of_range(blanks):
    with pytest.raises(ValueError):
        fsg.generate_grids(1, blanks=blanks)


@pytest.mark.parametrize("method", ["b", "v"])
def test_cli_matches_api(monkeypatch, tmp_path, small_cache, method):
    output = tmp_path / "puzzles.txt"
    extra = ["--grid-file", small_cache] if method == "v" else []
    run(
        monkeypatch,
        "-n",
        200 if method == "v" else 5,
        "--method",
        method,
        "--seed",
        2,
        "--blanks",
        40,
        "-o",
        output,
        *extra,
    )
    from_cli = [json.loads(line) for line in output.read_text().splitlines()]
    kwargs = {"grid_file": small_cache} if method == "v" else {}
    expected = fsg.generate_grids(len(from_cli), method=method, seed=2, blanks=40, **kwargs)
    assert from_cli == expected.tolist()


def test_cli_npy_puzzles(monkeypatch, tmp_path, small_cache):
    output = tmp_path / "puzzles.npy"
    run(
        monkeypatch,
        "-n",
        300,
        "--method",
        "v",
        "--grid-file",
        small_cache,
        "--format",
        "npy",
        "--seed",
        1,
        "--blanks",
        55,
        "-o",
        output,
    )
    puzzles = np.load(output)
    solutions = fsg.generate_grids(300, method="v", seed=1, grid_file=small_cache)
    assert_puzzles_of(puzzles, solutions, 55)


def test_cli_json_puzzles(monkeypatch):
    _, out = run(monkeypatch, "-n", 3, "--format", "json", "--seed", 1, "--blanks", 20)
    puzzles = json.loads(out)
    assert len(puzzles) == 3 and all(len(p) == 81 and p.count(0) == 20 for p in puzzles)


def test_terminal_shows_blanks_as_dots(monkeypatch):
    _, out = run(monkeypatch, "--seed", 1, "--blanks", 45, terminal=True)
    cells = [token for line in out.splitlines() for token in line.split()]
    assert len(cells) == 81 and cells.count(".") == 45 and "0" not in cells


def test_default_is_completed_grids(monkeypatch):
    _, out = run(monkeypatch, "-n", 2, "--seed", 1)
    assert all(0 not in json.loads(line) for line in out.splitlines())


@pytest.mark.parametrize("blanks", [-1, 82])
def test_cli_rejects_out_of_range(monkeypatch, blanks):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--blanks", blanks)
    assert error.value.code == 2
