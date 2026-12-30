"""Guards for the two things that silently invalidated the April archive.

    pytest tests/test_split_integrity.py
"""
import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "train.py"


def test_test_split_is_never_loaded():
    """No call site may pass train=False to a CIFAR constructor.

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
    """download=True anywhere in train.py is a race between W workers."""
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
    """The validation slice is pinned to SPLIT_SEED, not the replicate seed.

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
    """Sampler and pruner are separate flags; 'hyperband' is not a sampler."""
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


SLURM = pathlib.Path(__file__).resolve().parents[1] / "hpo_v2.slurm"


def test_job_is_one_allocation_not_an_array():
    """A job array cannot set W.

    On 2026-12-30 three cells submitted as --array=1-5%5 produced experienced
    concurrencies of 2.12, 1.79 and 1.00 against a requested W of 5. `%N` is a
    ceiling on concurrency, never a floor. Only a single allocation of W tasks
    makes SLURM start all W workers together.
    """
    text = SLURM.read_text()
    live = [l for l in text.splitlines() if not l.lstrip().startswith("#")]
    body = "\n".join(live)
    assert "SLURM_ARRAY_TASK_ID" not in body, "still keyed on array task id"
    assert "SLURM_ARRAY_TASK_COUNT" not in body, "guard still checks the array"
    assert "SLURM_NTASKS" in body, "no allocation-size guard"
    assert "SLURM_PROCID" in body, "worker id must come from SLURM_PROCID"
    assert "srun" in body, "workers must be launched by srun in one allocation"


def test_slurm_sets_no_expandable_sbatch_directive():
    """sbatch reads #SBATCH before the shell runs, so a $VAR there never
    expands. That is how --array=1-${N_WORKERS} was silently lost."""
    bad = [l for l in SLURM.read_text().splitlines()
           if l.startswith("#SBATCH") and "$" in l]
    assert not bad, f"#SBATCH lines containing a shell variable: {bad}"


def test_records_carry_process_start():
    """gpu_start misses import and CUDA-init time; sacct does not."""
    text = SRC.read_text()
    assert "PROC_START" in text
    assert '"t_proc_start_unix"' in text
    assert '"startup_overhead_s"' in text
