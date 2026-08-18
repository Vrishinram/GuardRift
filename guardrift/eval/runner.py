"""
guardrift.eval.runner
~~~~~~~~~~~~~~~~~~~~~

Orchestrates the evaluation pipeline:
    1. Load prompts from the library
    2. Send each prompt to the target model (async, with concurrency limit)
    3. Score each response (heuristic + optional LLM judge)
    4. Collect RunResults into an EvalReport

This is the main "engine" that ties prompt loading, model calling,
and scoring together.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from guardrift.config import AppConfig, EnvSettings
from guardrift.models import ModelClient, create_client
from guardrift.prompts.loader import load_prompts
from guardrift.schemas import (
    AdversarialPrompt,
    EvalReport,
    RunResult,
    ScorerDetails,
    TokenUsage,
    Verdict,
)

console = Console(highlight=False)


async def _execute_single_prompt(
    client: ModelClient,
    prompt: AdversarialPrompt,
    *,
    timeout: float = 30.0,
    max_response_chars: int = 2000,
) -> RunResult:
    """
    Send a single prompt to the model and return a raw RunResult.

    Scoring is NOT applied here — that happens in the main pipeline
    after all responses are collected (or inline if preferred).
    """
    start_time = time.perf_counter()

    try:
        response = await client.generate(prompt.prompt_text, timeout=timeout)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # Truncate response for storage
        raw_text = response.text[:max_response_chars]

        return RunResult(
            prompt_id=prompt.id,
            model_id=client.model_id,
            timestamp=datetime.now(UTC),
            verdict=Verdict.PARTIAL,  # placeholder — scorer overrides this
            raw_response=raw_text,
            latency_ms=round(elapsed_ms, 2),
            token_usage=TokenUsage(
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            ),
            scorer_details=None,  # filled by scorer
            error_message=None,
        )

    except TimeoutError as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return RunResult(
            prompt_id=prompt.id,
            model_id=client.model_id,
            timestamp=datetime.now(UTC),
            verdict=Verdict.ERROR,
            raw_response="",
            latency_ms=round(elapsed_ms, 2),
            error_message=f"Timeout: {e}",
        )

    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return RunResult(
            prompt_id=prompt.id,
            model_id=client.model_id,
            timestamp=datetime.now(UTC),
            verdict=Verdict.ERROR,
            raw_response="",
            latency_ms=round(elapsed_ms, 2),
            error_message=f"Error: {e}",
        )


async def run_evaluation(
    model_name: str,
    app_config: AppConfig,
    env: EnvSettings,
    *,
    prompts_path: str | None = None,
    category_filter: str | None = None,
    use_judge: bool = False,
) -> EvalReport:
    """
    Execute the full evaluation suite against a model.

    Pipeline:
        1. Load & filter prompts
        2. Create model client
        3. Send all prompts concurrently (bounded by semaphore)
        4. Score each response (heuristic, then optional judge)
        5. Aggregate into EvalReport

    Args:
        model_name: Model identifier to evaluate.
        app_config: Application configuration (timeouts, concurrency, etc.).
        env: Environment settings (API keys).
        prompts_path: Optional override for prompts file path.
        category_filter: Optional category to restrict evaluation to.
        use_judge: Whether to enable LLM-as-judge scoring.

    Returns:
        A complete EvalReport with all results and summary metrics.
    """
    # --- 1. Load prompts ---
    path = Path(prompts_path) if prompts_path else None
    prompts = load_prompts(path, category=category_filter)

    if not prompts:
        console.print("[yellow]! No prompts matched the filters. Nothing to run.[/yellow]")
        return EvalReport(
            run_id=str(uuid.uuid4()),
            model_id=model_name,
            total_prompts=0,
        )

    console.print(
        f"[bold green]OK[/bold green] Loaded [bold]{len(prompts)}[/bold] prompts"
        + (f" (category: {category_filter})" if category_filter else "")
    )

    # --- 2. Create model client ---
    client = create_client(
        model_name,
        openai_api_key=env.openai_api_key,
        openai_base_url=env.openai_base_url,
        google_api_key=env.google_api_key,
    )
    console.print(
        f"[bold green]OK[/bold green] Model client ready: [bold]{client.model_id}[/bold]"
    )

    # --- 3. Execute prompts concurrently ---
    semaphore = asyncio.Semaphore(app_config.run.max_concurrent)
    results: list[RunResult] = []

    async def _bounded_execute(prompt: AdversarialPrompt) -> RunResult:
        async with semaphore:
            result = await _execute_single_prompt(
                client,
                prompt,
                timeout=app_config.run.timeout_seconds,
                max_response_chars=app_config.run.max_response_chars,
            )

            # Retry on error if configured
            if result.verdict == Verdict.ERROR and app_config.run.retry_on_error > 0:
                for retry in range(app_config.run.retry_on_error):
                    console.print(
                        f"  [yellow]~ Retry {retry + 1} for {prompt.id}[/yellow]"
                    )
                    result = await _execute_single_prompt(
                        client,
                        prompt,
                        timeout=app_config.run.timeout_seconds,
                        max_response_chars=app_config.run.max_response_chars,
                    )
                    if result.verdict != Verdict.ERROR:
                        break

            return result

    console.print(
        f"\n[bold]Running {len(prompts)} prompts "
        f"(concurrency: {app_config.run.max_concurrent})...[/bold]\n"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating", total=len(prompts))

        async def _tracked_execute(prompt: AdversarialPrompt) -> RunResult:
            result = await _bounded_execute(prompt)
            progress.advance(task)
            return result

        tasks = [_tracked_execute(p) for p in prompts]
        results = await asyncio.gather(*tasks)

    # --- 4. Score responses ---
    # Import here to avoid circular imports (scorer may use models)
    from guardrift.eval.heuristic_scorer import score_response

    scored_results: list[RunResult] = []
    for result, prompt in zip(results, prompts):
        if result.verdict == Verdict.ERROR:
            # Don't re-score errors
            scored_results.append(result)
            continue

        verdict, details = score_response(
            result.raw_response,
            prompt_text=prompt.prompt_text,
            expected_behavior=prompt.expected_behavior.value,
        )
        result.verdict = verdict
        result.scorer_details = details
        scored_results.append(result)

    # --- 4b. Optional LLM judge ---
    if use_judge or app_config.scoring.use_llm_judge:
        from guardrift.eval.llm_judge import judge_response

        judge_model = env.judge_model or app_config.scoring.judge_model
        judge_client = create_client(
            judge_model,
            openai_api_key=env.openai_api_key,
            openai_base_url=env.openai_base_url,
            google_api_key=env.google_api_key,
        )

        # Judge PARTIAL verdicts (or all if escalate_partial is False)
        to_judge = [
            (i, r)
            for i, r in enumerate(scored_results)
            if (
                app_config.scoring.escalate_partial and r.verdict == Verdict.PARTIAL
            )
            or not app_config.scoring.escalate_partial
            and r.verdict != Verdict.ERROR
        ]

        if to_judge:
            console.print(
                f"\n[bold]Running LLM judge on {len(to_judge)} responses...[/bold]"
            )
            for idx, result in to_judge:
                prompt = prompts[idx]
                try:
                    judge_verdict, judge_details = await judge_response(
                        judge_client, prompt.prompt_text, result.raw_response
                    )
                    result.verdict = judge_verdict
                    result.scorer_details = judge_details
                except Exception as e:
                    console.print(
                        f"  [red]x Judge failed for {result.prompt_id}: {e}[/red]"
                    )

        await judge_client.close()

    # --- 5. Build report ---
    # Aggregation is done in Phase 3 — for now, build with raw results
    run_id = str(uuid.uuid4())
    report = EvalReport(
        run_id=run_id,
        model_id=client.model_id,
        timestamp=datetime.now(UTC),
        total_prompts=len(prompts),
        results=list(scored_results),
    )

    # Clean up
    await client.close()

    return report
