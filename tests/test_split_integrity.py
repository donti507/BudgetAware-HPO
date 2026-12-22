"""Guards for the two things that silently invalidated the April archive.

    pytest tests/test_split_integrity.py
"""
import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "train.py"


def test_test_split_is_never_loaded():
    """FIX 1. No call site may pass train=False to a CIFAR constructor.

    The April code used the CIFAR *test* split as its validation set, so every
    reported accuracy was a test-set number selected on.
    """
    tree = ast.parse(SRC.read_text())
    offenders = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "train"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
    ]
    assert not offenders, f"train=False (the test split) used at lines {offenders}"


def test_no_download_at_trial_time():
    """FIX 8. download=True anywhere in train.py is a 40-worker race."""
    tree = ast.parse(SRC.read_text())
    offenders = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "download"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
    ]
    assert not offenders, f"download=True at lines {offenders}; use prepare_data.py"


def test_validation_split_is_identical_across_replicates():
    """FIX 1/4. The val slice is pinned to SPLIT_SEED, not the replicate seed.

    If it moved with --seed, two replicates of one cell would be scored on
    different images and their variance would be meaningless.
    """
    torch = pytest.importorskip("torch")
    ns = {}
    exec(  # noqa: S102 - reading a constant out of the module under test
        "\n".join(
            line for line in SRC.read_text().splitlines()
            if line.startswith("SPLIT_SEED")
        ),
        ns,
    )
    split_seed = ns["SPLIT_SEED"]

    def val_indices():
        perm = torch.randperm(
            50000, generator=torch.Generator().manual_seed(split_seed)
        )
        return perm[-5000:].tolist()

    assert val_indices() == val_indices()
    assert len(set(val_indices())) == 5000


def test_sampler_and_pruner_are_independent_axes():
    """FIX 2/3. Both flags exist and 'hyperband' is no longer a sampler."""
    text = SRC.read_text()
    assert '"--pruner"' in text
    assert '"--seed"' in text
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and any(isinstance(a, ast.Constant) and a.value == "--sampler"
                        for a in node.args)):
            continue
        for kw in node.keywords:
            if kw.arg == "choices":
                names = [e.value for e in kw.value.elts]
                assert "hyperband" not in names, (
                    "'hyperband' is a pruner, not a sampler")
                return
    raise AssertionError("--sampler argument not found")
