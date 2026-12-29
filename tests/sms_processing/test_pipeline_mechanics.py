"""Tests for same-source admission vectors and stateful pipeline mechanics."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from stillcent_sms.account_resolution import DUPLICATE_WINDOW_MS
from stillcent_sms.admission import admission_action
from tests.sms_processing.synthetic_pipeline_harness import (
    InventedMessage,
    SuppliedRuntime,
    SyntheticPipelineRun,
)


BODY = "INR 17.25 was debited from account XX7654."


def _msg(
    source_id: str | None = "invented-1", *, body: str = BODY, time_ms: int = 1000
) -> InventedMessage:
    return InventedMessage(
        body,
        "SYNTHETIC",
        time_ms,
        "invented-connector" if source_id is not None else None,
        source_id,
    )


def _posted_json(body: str = BODY) -> str:
    def span(text: str) -> dict[str, Any]:
        start = body.index(text)
        return {"start_scalar": start, "end_scalar": start + len(text), "text": text}

    return json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "17.25", "currency": "INR", "evidence": span("INR 17.25")},
            "direction": {"value": "debit", "evidence": span("debited")},
            "account": {"reference": "XX7654", "evidence": span("XX7654")},
            "counterparty": None,
        }
    )


def test_shared_admission_vectors_and_retry_guards() -> None:
    vectors = json.loads((Path(__file__).parent / "golden/admission-v1.json").read_text())
    assert vectors["contract"] == "same-source-admission/1"
    for case in vectors["cases"]:
        values = {key: value for key, value in case.items() if key not in {"id", "action"}}
        assert admission_action(**values) == case["action"], case["id"]
    with pytest.raises(ValueError, match="retry requires"):
        admission_action(reliable_identity=True, existing_state=None, owner_retry=True)
    with pytest.raises(ValueError, match="unsupported admission state"):
        admission_action(reliable_identity=True, existing_state="bogus")  # type: ignore[arg-type]


def test_prefilter_and_none_tombstones_purge_bodies_and_reject_retry(tmp_path: Path) -> None:
    run = SyntheticPipelineRun(tmp_path / "run.sqlite")
    try:
        otp = _msg(body="Your OTP is 6824. Do not share it.")
        receipt = run.admit(otp)
        runtime = SuppliedRuntime([])
        assert receipt.route == "tombstoned_excluded"
        assert run.execute(receipt.operation_id, runtime).route == "tombstoned_excluded"
        assert runtime.calls == 0
        op_row = run.db.execute(
            "SELECT body_retained, evidence FROM operations WHERE id = ?",
            (receipt.operation_id,),
        ).fetchone()
        assert op_row["body_retained"] == 0 and op_row["evidence"] is None

        none_msg = _msg(
            "invented-none",
            body="INR 500.00 balance available in account XX7654.",
            time_ms=2000,
        )
        none_receipt = run.admit(none_msg)
        none_runtime = SuppliedRuntime(['{"decision":"none"}'])
        assert run.execute(none_receipt.operation_id, none_runtime).route == "tombstoned_none"
        none_row = run.db.execute(
            "SELECT body_retained, evidence FROM operations WHERE id = ?",
            (none_receipt.operation_id,),
        ).fetchone()
        assert none_row["body_retained"] == 0 and none_row["evidence"] is None
        with pytest.raises(ValueError, match="tombstoned"):
            run.admit(none_msg, retry_of=none_receipt.operation_id)

        # Altered evidence under the same reliable source identity raises conflict.
        with pytest.raises(ValueError, match="conflicts"):
            run.admit(_msg("invented-none", body="INR 999.00 balance in XX7654.", time_ms=2000))
    finally:
        run.close()


def test_five_minute_duplicate_window_and_resolution_actions(tmp_path: Path) -> None:
    run = SyntheticPipelineRun(tmp_path / "run.sqlite")
    try:
        assert DUPLICATE_WINDOW_MS == 300_000
        runtime = SuppliedRuntime([_posted_json(), _posted_json(), _posted_json(), _posted_json()])

        first = run.admit(_msg("id-1", time_ms=100_000))
        assert run.execute(first.operation_id, runtime).route == "review"
        run.confirm_account(first.operation_id, "acct-1")

        within_window = run.admit(_msg("id-2", time_ms=100_000 + DUPLICATE_WINDOW_MS - 1))
        assert run.execute(within_window.operation_id, runtime).route == "review"
        payload = json.loads(
            run.db.execute(
                "SELECT payload FROM operations WHERE id = ?", (within_window.operation_id,)
            ).fetchone()[0]
        )
        assert payload["reason_codes"] == ["duplicate_possible"]

        with pytest.raises(ValueError, match="separate"):
            run.resolve_duplicate(within_window.operation_id, action="invalid")
        run.resolve_duplicate(within_window.operation_id, action="separate")
        assert run.mechanics_summary()["transactions"] == 2

        dismiss_dup = run.admit(_msg("id-3", time_ms=100_000 + DUPLICATE_WINDOW_MS))
        assert run.execute(dismiss_dup.operation_id, runtime).route == "review"
        run.resolve_duplicate(dismiss_dup.operation_id, action="dismiss")
        dismissed_row = run.db.execute(
            "SELECT route, body_retained, evidence FROM operations WHERE id = ?",
            (dismiss_dup.operation_id,),
        ).fetchone()
        assert dismissed_row["route"] == "tombstoned_none"
        assert dismissed_row["body_retained"] == 0 and dismissed_row["evidence"] is None

        outside_window = run.admit(_msg("id-4", time_ms=100_000 + 2 * DUPLICATE_WINDOW_MS))
        assert run.execute(outside_window.operation_id, runtime).route == "transactions"
        assert run.mechanics_summary()["transactions"] == 3
    finally:
        run.close()


def test_crash_recovery_concurrency_and_resume_config_guard(tmp_path: Path) -> None:
    path = tmp_path / "race.sqlite"
    run = SyntheticPipelineRun(path)
    seed = run.admit(_msg("seed", time_ms=1_000))
    run.execute(seed.operation_id, SuppliedRuntime([_posted_json()]))
    run.confirm_account(seed.operation_id, "acct-1")
    op_inflight = run.admit(_msg("inflight", time_ms=500_000)).operation_id
    run.db.execute("UPDATE operations SET state = 'in_flight' WHERE id = ?", (op_inflight,))

    # Resuming with mismatched primary currency fails closed.
    with pytest.raises(ValueError, match="configuration mismatch"):
        SyntheticPipelineRun(path, primary_currency="USD", resume=True)

    other = SyntheticPipelineRun(path, resume=True)
    assert other.admit(_msg("inflight", time_ms=500_000)).action == "in_flight"
    assert other.recover_interrupted() == 1
    assert other.admit(_msg("inflight", time_ms=500_000)).route == "retryable"
    child = other.admit(_msg("inflight", time_ms=500_000), retry_of=op_inflight)
    assert other.execute(child.operation_id, SuppliedRuntime([_posted_json()])).route == "transactions"
    run.close()
    other.close()

    barrier = Barrier(2)

    class SynchronizedRuntime(SuppliedRuntime):
        def __call__(self, request: dict[str, Any], cancellation: Any) -> str:
            barrier.wait(timeout=10)
            return super().__call__(request, cancellation)

    def execute_one(source_id: str) -> str:
        lane = SyntheticPipelineRun(path, resume=True)
        try:
            rec = lane.admit(_msg(source_id, time_ms=1_000_000))
            return lane.execute(rec.operation_id, SynchronizedRuntime([_posted_json()])).route
        finally:
            lane.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        routes = sorted(pool.map(execute_one, ["race-a", "race-b"]))
    assert routes == ["review", "transactions"]


def test_stateful_lin1_regressions(tmp_path: Path) -> None:
    # LIN-1: fresh refuses existing run file; resume refuses partial/missing run file.
    run_path = tmp_path / "lin1.sqlite"
    run = SyntheticPipelineRun(run_path)
    try:
        with pytest.raises(FileExistsError):
            SyntheticPipelineRun(run_path)
        with pytest.raises(ValueError, match="existing regular run file"):
            SyntheticPipelineRun(tmp_path / "does_not_exist.sqlite", resume=True)

        # LIN-1: same text without reliable identity remains two distinct inputs/operations.
        anon_a = _msg(source_id=None, time_ms=10_000)
        anon_b = _msg(source_id=None, time_ms=10_000)
        rec_a = run.admit(anon_a)
        rec_b = run.admit(anon_b)
        assert rec_a.operation_id != rec_b.operation_id
        assert rec_a.action == "new" and rec_b.action == "new"

        # LIN-1: oversized amount and malformed unicode/JSON route to review (not interrupted).
        bad_amt = run.admit(_msg("oversized", time_ms=20_000))
        oversized_json = json.dumps(
            {
                "decision": "posted",
                "amount": {
                    "value": "999999999999999999999999.00",
                    "currency": "INR",
                    "evidence": {"start_scalar": 0, "end_scalar": 11, "text": "INR 17.25 w"},
                },
                "direction": {
                    "value": "debit",
                    "evidence": {"start_scalar": 14, "end_scalar": 21, "text": "debited"},
                },
                "account": {
                    "reference": "XX7654",
                    "evidence": {"start_scalar": 35, "end_scalar": 41, "text": "XX7654"},
                },
                "counterparty": None,
            }
        )
        assert run.execute(bad_amt.operation_id, SuppliedRuntime([oversized_json])).route == "review"
        bad_uni = run.admit(_msg("bad-unicode", time_ms=30_000))
        assert run.execute(bad_uni.operation_id, SuppliedRuntime(["\ud800"])).route == "review"
        assert (
            run.db.execute(
                "SELECT raw_output FROM attempts WHERE operation_id = ?", (bad_uni.operation_id,)
            ).fetchone()[0]
            is not None
        )

        # LIN-1: executing a stale ready parent after retry creation fences without model invocation.
        parent = run.admit(_msg("stale-parent", time_ms=40_000))
        child = run.admit(_msg("stale-parent", time_ms=40_000), retry_of=parent.operation_id)
        fenced_runtime = SuppliedRuntime([_posted_json()])
        stale_receipt = run.execute(parent.operation_id, fenced_runtime)
        assert stale_receipt.route == "superseded"
        assert stale_receipt.model_invoked is False
        assert fenced_runtime.calls == 0
        assert run.execute(child.operation_id, fenced_runtime).route == "review"

        # LIN-1: confirm_account rolls back account creation if ledger insert fails.
        run.db.execute(
            "INSERT INTO accounts VALUES ('acct-existing', 'bank_account', '[\"XX7654\"]')"
        )
        # Force ledger conflict on child's source_key while trying to confirm a new account id.
        run.db.execute(
            "INSERT INTO ledger VALUES (?, 'other-op', 'acct-existing', 'debit', 1725, 'INR', 40000, '{}')",
            (_msg("stale-parent", time_ms=40_000).reliable_key,),
        )
        with pytest.raises(Exception):
            run.confirm_account(child.operation_id, "acct-new-should-rollback")
        assert (
            run.db.execute(
                "SELECT 1 FROM accounts WHERE id = 'acct-new-should-rollback'"
            ).fetchone()
            is None
        )
    finally:
        run.close()
