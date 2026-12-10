from concurrent.futures import ThreadPoolExecutor

from techdoc.ui.budget import try_consume


def test_zero_limit_is_off_and_writes_nothing(tmp_path):
    path = tmp_path / "budget.db"
    assert all(try_consume(path, 0) for _ in range(5))
    assert not path.exists()


def test_stops_at_the_limit_and_persists(tmp_path):
    path = tmp_path / "nested" / "budget.db"
    assert [try_consume(path, 2, day="2026-01-01") for _ in range(4)] == [True, True, False, False]
    # A new connection (a restarted app) sees the same count.
    assert try_consume(path, 2, day="2026-01-01") is False


def test_resets_on_a_new_day(tmp_path):
    path = tmp_path / "budget.db"
    assert try_consume(path, 1, day="2026-01-01")
    assert try_consume(path, 1, day="2026-01-02")


def test_concurrent_sessions_cannot_exceed_the_limit(tmp_path):
    path = tmp_path / "budget.db"
    with ThreadPoolExecutor(max_workers=16) as pool:
        granted = list(pool.map(lambda _: try_consume(path, 20, day="2026-01-01"), range(100)))
    assert sum(granted) == 20


def test_unusable_counter_refuses(tmp_path):
    path = tmp_path / "budget.db"
    path.write_text("not a database" * 100)
    assert try_consume(path, 5) is False
