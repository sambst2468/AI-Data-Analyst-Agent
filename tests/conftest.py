import os
import sys
from collections.abc import Iterator

import pytest


def _snapshot_env() -> dict[str, str]:
    return {key: val for key, val in os.environ.items() if key != "PYTEST_CURRENT_TEST"}


def get_process_rlimit_as() -> tuple[int, int] | None:
    """Return the current process RLIMIT_AS tuple on POSIX, or None on Windows."""
    if sys.platform == "win32":
        return None
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    return (int(soft), int(hard))


def assert_process_invariants(
    env_before: dict[str, str],
    rlimit_before: tuple[int, int] | None,
    *,
    env_after: dict[str, str] | None = None,
    rlimit_after: tuple[int, int] | None = None,
) -> None:
    """Fail immediately if the test process environment or RLIMIT_AS changed."""
    actual_env = _snapshot_env() if env_after is None else env_after
    actual_rlimit = get_process_rlimit_as() if rlimit_after is None else rlimit_after

    assert actual_env == env_before, (
        "Pytest process os.environ mutated during test execution: "
        f"missing={sorted(set(env_before) - set(actual_env))}, "
        f"added={sorted(set(actual_env) - set(env_before))}"
    )
    assert actual_rlimit == rlimit_before, (
        f"Pytest process RLIMIT_AS mutated from {rlimit_before} to {actual_rlimit}"
    )


@pytest.fixture(scope="session", autouse=True)
def guard_session_process_invariants() -> Iterator[None]:
    """Verify pytest process environment and memory limit stay intact across the session."""
    env_before = _snapshot_env()
    rlimit_before = get_process_rlimit_as()
    yield
    assert_process_invariants(env_before, rlimit_before)


@pytest.fixture(autouse=True)
def guard_test_process_invariants() -> Iterator[None]:
    """Verify each test leaves pytest process environment and memory limit unchanged."""
    env_before = _snapshot_env()
    rlimit_before = get_process_rlimit_as()
    yield
    assert_process_invariants(env_before, rlimit_before)
