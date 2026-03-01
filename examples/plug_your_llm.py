"""Cogniarch LLM Quickstart — Plug Your LLM in 5 Minutes

This script demonstrates how to integrate any OpenAI-compatible LLM endpoint
into cogniarch. Test your LLM against personality-driven baselines in a quick
100-tick survival simulation.

Supported providers:
- ollama: Local models via Ollama (http://localhost:11434)
- openai: OpenAI API (gpt-4o, gpt-3.5-turbo, etc.)
- anthropic: Anthropic Claude API (via openai-compatible proxy)
- vllm: vLLM local server (http://localhost:8000)
- lmstudio: LM Studio local server (http://localhost:1234)
- custom: Any OpenAI-compatible endpoint

Usage:
    python examples/plug_your_llm.py ollama
    python examples/plug_your_llm.py ollama --model llama3.2
    python examples/plug_your_llm.py openai --model gpt-4o --api-key sk-...
    python examples/plug_your_llm.py anthropic --model claude-sonnet-4-20250514 --api-key sk-ant-...
    python examples/plug_your_llm.py custom --url http://localhost:8080/v1 --model mymodel
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Add parent directory to path for local development
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine

# Provider presets: URL templates and default models
PROVIDERS = {
    "ollama": {
        "base_url": "http://localhost:11434",
        "default_model": "llama3.2",
        "install_hint": "Install: https://ollama.com/download\nStart: ollama serve",
    },
    "openai": {
        "base_url": "https://api.openai.com",
        "default_model": "gpt-4o-mini",
        "install_hint": "Get API key from: https://platform.openai.com/api-keys",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "default_model": "claude-sonnet-4-20250514",
        "install_hint": "Get API key from: https://console.anthropic.com/settings/keys",
    },
    "vllm": {
        "base_url": "http://localhost:8000",
        "default_model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "install_hint": "Install: pip install vllm\nStart: vllm serve <model-name>",
    },
    "lmstudio": {
        "base_url": "http://localhost:1234",
        "default_model": "local-model",
        "install_hint": "Download from: https://lmstudio.ai/",
    },
    "custom": {
        "base_url": "",
        "default_model": "default",
        "install_hint": "Provide --url and --model flags",
    },
}


def print_header(provider: str, base_url: str, model: str):
    """Print fancy header for the quickstart."""
    console = Console()
    header_text = f"""[bold cyan]cogniarch — Plug Your LLM[/bold cyan]
[dim]Testing:[/dim] {provider} @ {base_url}
[dim]Model:[/dim] {model}"""
    console.print(Panel(header_text, border_style="cyan"))
    console.print()


def verify_connection(base_url: str, model: str, api_key: str) -> tuple[bool, str, float]:
    """Test connection to LLM endpoint.

    Returns:
        (success: bool, message: str, latency: float)
    """
    try:
        from openai import OpenAI

        client = OpenAI(base_url=base_url + "/v1", api_key=api_key or "not-needed")

        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say 'online' if you can read this."}],
            max_tokens=10,
            temperature=0.0,
        )
        latency = time.time() - start

        if response.choices and response.choices[0].message.content:
            return True, "✓ Connection verified", latency
        return False, "❌ No response from model", 0.0

    except ImportError:
        return False, "❌ openai package not installed (pip install openai)", 0.0
    except ConnectionError as e:
        return False, f"❌ Connection refused: {e}", 0.0
    except Exception as e:
        return False, f"❌ Error: {str(e)[:100]}", 0.0


def run_simulation(
    base_url: str,
    model: str,
    api_key: str,
    ticks: int,
    num_agents: int,
) -> dict[str, Any]:
    """Run simulation with 1 LLM agent + personality baselines.

    Args:
        base_url: OpenAI-compatible endpoint URL
        model: Model name
        api_key: API key (if needed)
        ticks: Number of ticks to run
        num_agents: Total agents (1 will be LLM-powered)

    Returns:
        Results dict with per-agent stats
    """
    console = Console()

    # Configure simulation
    config = SimulationConfig(
        world_width=20,
        world_height=20,
        num_agents=num_agents,
        max_ticks=ticks,
        seed=42,
        llm_strategy_enabled=False,  # We'll override manually for one agent
    )

    # Initialize engine and spawn agents
    engine = SimulationEngine(config)
    engine.setup_multi_agent()

    # Override first agent's strategy with LLM
    from cogniarch.cognition.strategies.llm import LLMStrategy

    first_agent = engine.agents[0]
    llm_strategy = LLMStrategy(
        base_url=base_url + "/v1",
        model=model,
        call_interval=5,  # Call LLM every 5 ticks
        api_key=api_key,
        archetype=first_agent.profile.archetype,
        prompt_version="v2_rich",
    )

    # Inject LLM strategy into first agent's awareness loop
    awareness_loop = engine.registry.get_awareness_loop(first_agent.agent_id)
    if awareness_loop:
        awareness_loop.strategy = llm_strategy

    console.print(
        f"[2/4] Setup complete — {first_agent.profile.name} now uses LLMStrategy", style="green"
    )
    console.print()

    # Run simulation with progress updates
    console.print("[3/4] Running simulation...", style="green")
    llm_decisions = []

    while not engine.is_over():
        engine.step_all()

        # Track LLM decisions
        if awareness_loop and awareness_loop.last_intention:
            intention = awareness_loop.last_intention
            if engine.state.tick % 5 == 0:  # LLM call interval
                llm_decisions.append(
                    {
                        "tick": engine.state.tick,
                        "goal": intention.primary_goal,
                        "confidence": intention.confidence,
                    }
                )
                if engine.state.tick % 25 == 0:  # Print every 25 ticks
                    console.print(
                        f"  Tick {engine.state.tick}/{ticks} — "
                        f"{first_agent.profile.name} (LLM) chose: "
                        f"[bold]{intention.primary_goal}[/bold] "
                        f"(confidence: {intention.confidence:.2f})"
                    )

    console.print()
    console.print("[4/4] Simulation complete!", style="green")
    console.print()

    # Collect results
    results = {
        "total_ticks": engine.state.tick,
        "agents": [],
        "llm_decisions": llm_decisions,
    }

    for agent in engine.agents:
        is_llm = agent.agent_id == first_agent.agent_id
        results["agents"].append(
            {
                "name": agent.profile.name,
                "archetype": agent.profile.archetype,
                "type": "LLM" if is_llm else "Personality",
                "survived": agent.alive,
                "ticks_alive": agent.ticks_alive,
                "actions_taken": agent.ticks_alive,  # Simplified
                "final_needs": agent.needs.copy() if hasattr(agent, "needs") else {},
            }
        )

    return results


def print_results(results: dict[str, Any], latency: float):
    """Print nice results table."""
    console = Console()

    table = Table(title="Simulation Results", show_header=True, header_style="bold cyan")
    table.add_column("Agent", style="dim", width=15)
    table.add_column("Type", justify="center", width=12)
    table.add_column("Survived", justify="center", width=12)
    table.add_column("Duration", justify="right", width=10)
    table.add_column("LLM Calls", justify="right", width=10)

    for agent_data in results["agents"]:
        survived_icon = "✓" if agent_data["survived"] else "✗"
        survived_text = (
            f"[green]{survived_icon}[/green]"
            if agent_data["survived"]
            else f"[red]{survived_icon}[/red]"
        )

        llm_calls = (
            str(len(results["llm_decisions"])) if agent_data["type"] == "LLM" else "—"
        )

        table.add_row(
            agent_data["name"],
            agent_data["type"],
            survived_text,
            f"{agent_data['ticks_alive']}t",
            llm_calls,
        )

    console.print(table)
    console.print()

    # Summary stats
    llm_agent = results["agents"][0]
    avg_confidence = (
        sum(d["confidence"] for d in results["llm_decisions"]) / len(results["llm_decisions"])
        if results["llm_decisions"]
        else 0.0
    )

    console.print(f"[bold]LLM Performance:[/bold]")
    console.print(f"  Avg decision confidence: {avg_confidence:.2f}")
    console.print(f"  Avg inference latency: {latency*1000:.0f}ms")
    console.print(
        f"  Survival: {'✓' if llm_agent['survived'] else '✗'} ({llm_agent['ticks_alive']} ticks)"
    )
    console.print()

    # Show decision breakdown
    if results["llm_decisions"]:
        goal_counts: dict[str, int] = {}
        for dec in results["llm_decisions"]:
            goal_counts[dec["goal"]] = goal_counts.get(dec["goal"], 0) + 1

        console.print(f"[bold]Decision breakdown:[/bold]")
        for goal, count in sorted(goal_counts.items(), key=lambda x: -x[1]):
            console.print(f"  {goal}: {count}")


def main():
    parser = argparse.ArgumentParser(
        description="Plug your LLM into cogniarch in 5 minutes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "provider",
        choices=list(PROVIDERS.keys()),
        help="LLM provider (ollama, openai, anthropic, vllm, lmstudio, custom)",
    )
    parser.add_argument("--model", type=str, help="Model name (provider-specific)")
    parser.add_argument("--api-key", type=str, default="", help="API key (if required)")
    parser.add_argument("--url", type=str, help="Custom base URL (for 'custom' provider)")
    parser.add_argument(
        "--ticks", type=int, default=100, help="Simulation length in ticks (default: 100)"
    )
    parser.add_argument(
        "--agents", type=int, default=5, help="Total agents (default: 5, 1 will be LLM)"
    )

    args = parser.parse_args()

    # Resolve provider config
    provider_config = PROVIDERS[args.provider]
    base_url = args.url if args.url else provider_config["base_url"]
    model = args.model if args.model else provider_config["default_model"]
    api_key = args.api_key

    if args.provider == "custom" and not args.url:
        print("Error: --url is required for custom provider")
        print(provider_config["install_hint"])
        sys.exit(1)

    if not base_url:
        print(f"Error: Could not determine base URL for provider '{args.provider}'")
        sys.exit(1)

    # Print header
    print_header(args.provider, base_url, model)

    console = Console()

    # Step 1: Verify connection
    console.print("[1/4] Verifying connection...", style="green")
    success, message, latency = verify_connection(base_url, model, api_key)
    console.print(f"  {message}", style="green" if success else "red")

    if not success:
        console.print()
        console.print(f"[yellow]Troubleshooting:[/yellow]")
        console.print(f"  {provider_config['install_hint']}")
        sys.exit(1)

    console.print(f"  Latency: {latency*1000:.0f}ms", style="dim")
    console.print()

    # Step 2-4: Run simulation
    try:
        results = run_simulation(
            base_url=base_url,
            model=model,
            api_key=api_key,
            ticks=args.ticks,
            num_agents=args.agents,
        )

        # Print results
        print_results(results, latency)

        # Success message
        console.print("✨ [bold green]LLM integration successful![/bold green]", justify="center")
        console.print()
        console.print(
            "Next steps:", style="bold cyan"
        )
        console.print("  1. Run full benchmark: python examples/plug_your_llm.py --benchmark")
        console.print(
            f"  2. Enable LLM in CLI: cogniarch --llm --llm-url {base_url} --llm-model {model}"
        )
        console.print("  3. Check out examples/llm_benchmark.yaml for experiment configs")

    except KeyboardInterrupt:
        console.print("\n\n[yellow]Simulation interrupted[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n\n[red]Error during simulation: {e}[/red]")
        import traceback

        console.print(traceback.format_exc(), style="dim")
        sys.exit(1)


if __name__ == "__main__":
    main()
