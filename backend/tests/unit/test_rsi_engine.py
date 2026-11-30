"""Unit tests for Phase 09 RSI state machine, search space, optimizer and store."""

from pathlib import Path

import pytest
from evorag.config import RSIStorageSettings
from evorag.rsi_analysis import (
    analyze_failure_patterns,
    generate_hypotheses,
    prioritize_opportunities,
)
from evorag.rsi_optimizer import (
    compute_composite_utility,
    generate_candidates,
    rank_candidates_pareto,
)
from evorag.rsi_search_space import default_tunable_parameters, validate_candidate
from evorag.rsi_state import IllegalRSITransitionError, RSIStateMachine
from evorag.rsi_store import RSIStore
from evorag.rsi_types import CandidateConfiguration, CandidateScore, RSIBudget


def test_rsi_state_machine_and_budgets() -> None:
    sm = RSIStateMachine(RSIBudget(max_cycles=1, max_experiments=2))
    assert not sm.is_terminal()
    sm.transition("collecting_feedback", "start")
    sm.transition("analyzing_failures", "analyze")
    assert sm.can_start_cycle()
    sm.record_cycle()
    assert not sm.can_start_cycle()
    assert sm.can_run_experiment("fp1")
    sm.record_experiment("fp1")
    assert not sm.can_run_experiment("fp1")
    sm.transition("inconclusive", "done")
    assert sm.is_terminal()
    with pytest.raises(IllegalRSITransitionError):
        sm.transition("generating_candidates", "illegal")


def test_search_space_validation_and_reward_hacking_rejection() -> None:
    base = default_tunable_parameters()
    bad_param = CandidateConfiguration(
        candidate_id="c1",
        parent_fingerprint="p0",
        fingerprint="f1",
        hypothesis_id="h1",
        changes={"resources.minimum_free_ram_gb": 0.1},
        parameters={**base, "resources.minimum_free_ram_gb": 0.1},
    )
    res = validate_candidate(bad_param)
    assert not res.valid and "disallowed_parameter:resources.minimum_free_ram_gb" in res.errors

    out_of_range = CandidateConfiguration(
        candidate_id="c2",
        parent_fingerprint="p0",
        fingerprint="f2",
        hypothesis_id="h1",
        changes={"bm25.k1": 99.0},
        parameters={**base, "bm25.k1": 99.0},
    )
    assert not validate_candidate(out_of_range).valid

    reindex = CandidateConfiguration(
        candidate_id="c3",
        parent_fingerprint="p0",
        fingerprint="f3",
        hypothesis_id="h1",
        changes={"bm25.k1": 1.2},
        parameters={**base, "bm25.k1": 1.2},
        requires_reindexing=True,
    )
    assert "reindexing_not_allowed" in validate_candidate(reindex, allow_reindexing=False).errors

    # Cover int/float/bool/enum type, range, and cross-field validation errors.
    for bad_changes in (
        {"reranking.enabled": "yes"},
        {"fusion.k": "sixty"},
        {"fusion.k": 999},
        {"bm25.k1": True},
        {"adaptive_rag.default_strategy": "invalid_enum"},
        {"retrieval.final_top_k": 8, "retrieval.dense_top_k": 5, "retrieval.sparse_top_k": 2},
    ):
        cand = CandidateConfiguration(
            candidate_id="bad",
            parent_fingerprint="p0",
            fingerprint="f_bad",
            hypothesis_id="h1",
            changes=bad_changes,
            parameters={**base, **bad_changes},
        )
        assert not validate_candidate(cand).valid


def test_analysis_optimization_and_pareto_ranking() -> None:
    patterns = analyze_failure_patterns(
        {
            "missing_relevant_documents": 12,
            "incorrect_retrieval_ranking": 5,
            "incomplete_evidence_coverage": 4,
            "other_minor": 1,
        },
        minimum_samples=3,
    )
    assert prioritize_opportunities(()) == ()
    opps = prioritize_opportunities(patterns)
    hyps = generate_hypotheses(opps, max_hypotheses=4)
    assert len(hyps) == 3

    other_hyps = generate_hypotheses(
        prioritize_opportunities(
            analyze_failure_patterns(
                {"incomplete_evidence_coverage": 5, "context_budget_overflow": 4},
                minimum_samples=1,
            )
        ),
        max_hypotheses=3,
    )
    assert len(other_hyps) == 2

    base = default_tunable_parameters()
    c_coord = generate_candidates(base, hyps, strategy="coordinate_search", max_candidates=2)
    c_rand1 = generate_candidates(
        base, hyps, strategy="seeded_random_search", max_candidates=2, seed=42
    )
    c_rand2 = generate_candidates(
        base, hyps, strategy="seeded_random_search", max_candidates=2, seed=42
    )
    c_loc = generate_candidates(base, hyps, strategy="local_refinement", max_candidates=2)
    c_pareto = generate_candidates(base, hyps, strategy="pareto_selection", max_candidates=3)
    assert len(c_coord) == 2 and c_rand1 == c_rand2 and len(c_loc) == 2 and len(c_pareto) == 3

    util = compute_composite_utility(
        retrieval_quality=0.8, answer_correctness=0.8, faithfulness=0.9, citation_quality=1.0
    )
    assert util == pytest.approx(0.86)
    assert (
        compute_composite_utility(
            retrieval_quality=None, answer_correctness=0.8, faithfulness=0.9, citation_quality=1.0
        )
        is None
    )

    s1 = CandidateScore(
        candidate_id="a",
        fingerprint="fa",
        primary_metric=0.9,
        p95_latency_ms=10.0,
        passed_gates=True,
    )
    s2 = CandidateScore(
        candidate_id="b",
        fingerprint="fb",
        primary_metric=0.7,
        p95_latency_ms=20.0,
        passed_gates=True,
    )
    ranked = rank_candidates_pareto([s2, s1])
    assert ranked.ranked[0].candidate_id == "a" and ranked.ranked[0].pareto_optimal is True


def test_rsi_store_and_versions(tmp_path: Path) -> None:
    from evorag.rsi_cli import main as rsi_cli_main

    store = RSIStore(tmp_path / "rsi.sqlite3", RSIStorageSettings())
    active = store.active_version()
    assert active.version_id == "v0_baseline" and active.active is True
    assert rsi_cli_main(["status"]) == 0
    assert rsi_cli_main(["configurations"]) == 0
    assert rsi_cli_main(["recommendations"]) == 0


def test_rsi_optimizer_branches_and_engine_governance(tmp_path: Path) -> None:
    from evorag.config import EvaluationStorageSettings, Settings
    from evorag.dataset_registry import DatasetRegistry
    from evorag.experiment_runner import ExperimentRunner
    from evorag.experiment_store import ExperimentStore
    from evorag.rsi_engine import RSIEngine
    from evorag.rsi_interfaces import RSIFeedbackInterface
    from evorag.rsi_types import ImprovementHypothesis, PromotionRecommendation
    from evorag.tracing import TraceStore

    base = default_tunable_parameters()
    bad_hyp = ImprovementHypothesis(
        hypothesis_id="h_bad",
        pattern_ids=("p1",),
        proposed_changes={"resources.minimum_free_ram_gb": 0.1},
        expected_benefit="test",
        possible_regression="none",
    )
    assert (
        generate_candidates(base, [bad_hyp], strategy="coordinate_search", max_candidates=2) == ()
    )
    assert (
        len(
            generate_candidates(
                base, [], strategy="seeded_random_search", max_candidates=10, seed=7
            )
        )
        == 10
    )
    assert len(generate_candidates(base, [], strategy="local_refinement", max_candidates=1)) == 1

    settings = Settings()
    store = RSIStore(tmp_path / "rsi.sqlite3", RSIStorageSettings())
    traces = TraceStore(tmp_path / "traces.sqlite3", settings.tracing)
    exp_store = ExperimentStore(tmp_path / "eval.sqlite3", EvaluationStorageSettings())
    runner = ExperimentRunner(settings, DatasetRegistry(), exp_store, None)  # type: ignore[arg-type]
    engine = RSIEngine(
        settings=settings,
        store=store,
        feedback=RSIFeedbackInterface(settings, traces),
        runner=runner,
    )

    with pytest.raises(KeyError, match="recommendation_not_found"):
        engine.approve_recommendation("missing", approved_by="owner")
    with pytest.raises(KeyError, match="approval_not_found"):
        engine.promote_approved("missing")
    with pytest.raises(KeyError, match="target_version_not_found"):
        engine.rollback_to("missing", reason="test")

    from datetime import UTC, datetime

    from evorag.rsi_types import RSICycle, RSIExecutionTrace, RSIReport

    active = store.active_version()
    stale_rec = PromotionRecommendation(
        recommendation_id="rec_stale",
        baseline_fingerprint="different_fp",
        candidate_fingerprint="cand_fp",
        changes={"bm25.k1": 1.3},
        expected_benefit="test",
        execution_mode="offline_simulated",
        eligible_for_live_promotion=False,
        rollback_target_version=active.version_id,
        known_limitations="none",
        created_at=datetime.now(UTC),
    )
    now = datetime.now(UTC)
    store.save_cycle_report(
        RSIReport(
            cycle=RSICycle(
                cycle_id="c1",
                status="awaiting_approval",
                strategy="coordinate_search",
                outcome="improvement_recommended",
                started_at=now,
                finished_at=now,
                baseline_fingerprint="different_fp",
            ),
            trace=RSIExecutionTrace(
                cycle_id="c1",
                state_history=("idle", "awaiting_approval"),
                hypotheses_generated=1,
                candidates_generated=1,
                candidates_rejected=0,
                experiments_run=1,
                outcome="improvement_recommended",
                elapsed_ms=1.0,
            ),
            recommendation=stale_rec,
        )
    )
    with pytest.raises(ValueError, match="stale_recommendation_baseline_changed"):
        engine.approve_recommendation("rec_stale", approved_by="owner")

    valid_rec = stale_rec.model_copy(
        update={"recommendation_id": "rec_valid", "baseline_fingerprint": active.fingerprint}
    )
    store.save_cycle_report(
        RSIReport(
            cycle=RSICycle(
                cycle_id="c2",
                status="awaiting_approval",
                strategy="coordinate_search",
                outcome="improvement_recommended",
                started_at=now,
                finished_at=now,
                baseline_fingerprint=active.fingerprint,
            ),
            trace=RSIExecutionTrace(
                cycle_id="c2",
                state_history=("idle", "awaiting_approval"),
                hypotheses_generated=1,
                candidates_generated=1,
                candidates_rejected=0,
                experiments_run=1,
                outcome="improvement_recommended",
                elapsed_ms=1.0,
            ),
            recommendation=valid_rec,
        )
    )
    with pytest.raises(ValueError, match="offline_result_cannot_authorize_live_promotion"):
        engine.approve_recommendation(
            "rec_valid", approved_by="owner", activation_scope="live_runtime"
        )

    approval = engine.approve_recommendation("rec_valid", approved_by="owner")
    with pytest.raises(KeyError, match="candidate_parameters_not_found"):
        engine.promote_approved(approval.approval_id)


def test_rsi_engine_two_cycle_and_inconclusive_paths(tmp_path: Path) -> None:
    import asyncio
    from datetime import UTC, datetime

    from evorag.config import Settings
    from evorag.eval_types import (
        AbstentionConfusionMatrix,
        EvaluationRun,
        EvaluationRunResult,
        ExperimentComparison,
        ExperimentConfiguration,
        MetricResult,
    )
    from evorag.rsi_engine import RSIEngine
    from evorag.rsi_interfaces import RSIFeedbackInterface
    from evorag.tracing import TraceStore

    base_settings = Settings()
    settings = base_settings.model_copy(
        update={
            "rsi": base_settings.rsi.model_copy(
                update={
                    "enabled": True,
                    "max_cycles": 2,
                    "max_candidates_per_cycle": 2,
                    "max_experiments": 6,
                }
            )
        }
    )

    def _fake_report(run_id: str, recall: float) -> EvaluationRunResult:
        now = datetime.now(UTC)
        return EvaluationRunResult(
            run=EvaluationRun(
                run_id=run_id,
                status="completed",
                config_fingerprint="fp",
                dataset_id="d",
                dataset_version="v1",
                split="dev",
                execution_mode="offline",
                total_cases=2,
                completed_cases=2,
                started_at=now,
                finished_at=now,
            ),
            config=ExperimentConfiguration(
                dataset_id="d",
                dataset_version="v1",
                split="dev",
            ),
            metrics=(
                MetricResult(name="recall_at_k", value=recall),
                MetricResult(name="answer_token_f1", value=recall),
                MetricResult(name="faithfulness", value=0.95),
                MetricResult(name="citation_validity", value=1.0),
            ),
            abstention=AbstentionConfusionMatrix(),
            p95_latency_ms=10.0,
            additional_peak_ram_mib=1.0,
        )

    class _TwoCycleRunner:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls = 0

        async def run(self, exp: object, **kwargs: object) -> EvaluationRunResult:
            self.calls += 1
            if self.mode == "regress":
                score = 0.80 if self.calls == 1 else 0.50
            else:
                score = 0.70 + (self.calls * 0.05)
            return _fake_report(f"r{self.calls}", score)

        def compare(self, base_id: str, cand_id: str) -> ExperimentComparison:
            verdict = "regressed" if self.mode == "regress" else "improved"
            return ExperimentComparison(
                baseline_run_id=base_id,
                candidate_run_id=cand_id,
                deltas=(),
                overall_verdict=verdict,  # type: ignore[arg-type]
            )

    traces = TraceStore(tmp_path / "t.sqlite3", settings.tracing)
    feedback = RSIFeedbackInterface(settings, traces)

    async def _run_all() -> None:
        store_reg = RSIStore(tmp_path / "rsi_reg.sqlite3", RSIStorageSettings())
        eng_reg = RSIEngine(
            settings=settings,
            store=store_reg,
            feedback=feedback,
            runner=_TwoCycleRunner("regress"),  # type: ignore[arg-type]
        )
        res_reg = await eng_reg.run_cycle(max_dev_cases=2)
        assert res_reg.cycle.outcome == "inconclusive"
        assert store_reg.active_version().version_id == "v0_baseline"

        store_imp = RSIStore(tmp_path / "rsi_imp.sqlite3", RSIStorageSettings())
        eng_imp = RSIEngine(
            settings=settings,
            store=store_imp,
            feedback=feedback,
            runner=_TwoCycleRunner("improve"),  # type: ignore[arg-type]
        )
        res_imp = await eng_imp.run_cycle(max_dev_cases=2)
        assert res_imp.cycle.outcome in {
            "improvement_recommended",
            "no_improvement",
            "inconclusive",
        }
        assert store_imp.active_version().version_id == "v0_baseline"

    asyncio.run(_run_all())
