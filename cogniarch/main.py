"""Entry point for the cogniarch simulation."""

from __future__ import annotations

import sys
import time

from cogniarch.cognition.loop import HardcodedCognitiveLoop
from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine
from cogniarch.simulation.renderer import Renderer

VERSION = "0.2.0"


def _delegate_experiment(yaml_path: str) -> None:
    """Delegate to the experiment subsystem CLI."""
    from cogniarch.experiments.__main__ import main as experiments_main

    original_argv = sys.argv
    sys.argv = ["cogniarch-experiments", "run", yaml_path]
    try:
        experiments_main()
    finally:
        sys.argv = original_argv


def _delegate_analyze(path: str) -> None:
    """Delegate to the analysis subsystem CLI."""
    from cogniarch.analysis.__main__ import main as analysis_main

    original_argv = sys.argv
    sys.argv = ["cogniarch-analysis", "report", path]
    try:
        analysis_main()
    finally:
        sys.argv = original_argv


def main():
    """Run the simulation."""
    from cogniarch.logging_config import setup_logging
    setup_logging()

    config = SimulationConfig()

    # Parse CLI args
    tick_delay = 0.1
    headless = False
    multi_agent = True
    follow_idx = 0
    checkpoint_path = None
    generate_dashboard = False
    viz_path = None
    serve_dashboard = False
    live_mode = False
    live_port = config.live_port
    plugins_dir = None
    experiment_file = None
    analyze_path = None

    def _parse_int(arg: str, name: str, *, min_val: int = 0) -> int:
        """Parse integer CLI arg with validation."""
        raw = arg.split("=")[1]
        try:
            val = int(raw)
        except ValueError:
            print(f"  Error: {name} requires an integer, got '{raw}'")
            sys.exit(1)
        if val < min_val:
            print(f"  Error: {name} must be >= {min_val}, got {val}")
            sys.exit(1)
        return val

    def _parse_float(arg: str, name: str, *, min_val: float = 0.0) -> float:
        """Parse float CLI arg with validation."""
        raw = arg.split("=")[1]
        try:
            val = float(raw)
        except ValueError:
            print(f"  Error: {name} requires a number, got '{raw}'")
            sys.exit(1)
        if val < min_val:
            print(f"  Error: {name} must be >= {min_val}, got {val}")
            sys.exit(1)
        return val

    for arg in sys.argv[1:]:
        if arg == "--fast":
            tick_delay = 0.01
        elif arg == "--headless":
            headless = True
            tick_delay = 0.0
        elif arg.startswith("--delay="):
            tick_delay = _parse_float(arg, "--delay")
        elif arg.startswith("--ticks="):
            config.max_ticks = _parse_int(arg, "--ticks", min_val=1)
        elif arg.startswith("--agents="):
            config.num_agents = _parse_int(arg, "--agents", min_val=1)
        elif arg == "--single":
            multi_agent = False
        elif arg == "--llm":
            config.llm_strategy_enabled = True
        elif arg.startswith("--llm-url="):
            config.llm_base_url = arg.split("=", 1)[1]
        elif arg.startswith("--llm-key="):
            config.llm_api_key = arg.split("=", 1)[1]
        elif arg.startswith("--model="):
            config.llm_model = arg.split("=", 1)[1]
        elif arg.startswith("--follow="):
            follow_idx = _parse_int(arg, "--follow")
        elif arg.startswith("--seed="):
            config.seed = _parse_int(arg, "--seed")
        elif arg == "--record":
            config.trajectory_recording = True
        elif arg == "--dashboard":
            generate_dashboard = True
            config.trajectory_recording = True  # Dashboard requires recording
        elif arg.startswith("--viz="):
            viz_path = arg.split("=", 1)[1]
        elif arg == "--serve":
            serve_dashboard = True
        elif arg.startswith("--architecture="):
            config.default_architecture = arg.split("=", 1)[1]
        elif arg.startswith("--load="):
            checkpoint_path = arg.split("=", 1)[1]
        elif arg.startswith("--checkpoint="):
            config.checkpoint_interval = _parse_int(arg, "--checkpoint", min_val=1)
        elif arg == "--tom":
            config.theory_of_mind_enabled = True
        elif arg == "--evolution":
            config.evolution_enabled = True
        elif arg == "--coalitions":
            config.coalitions_enabled = True
        elif arg == "--live":
            live_mode = True
        elif arg.startswith("--live-port="):
            live_mode = True
            live_port = _parse_int(arg, "--live-port", min_val=1)
            if live_port > 65535:
                print(f"  Error: --live-port must be <= 65535, got {live_port}")
                sys.exit(1)
        elif arg == "--language":
            config.language_enabled = True
        elif arg == "--metacognition":
            config.metacognition_enabled = True
        elif arg == "--cultural":
            config.cultural_transmission_enabled = True
        elif arg == "--effectiveness":
            config.effectiveness_scoring_enabled = True
        elif arg == "--threshold-learning":
            config.threshold_learning_enabled = True
        elif arg.startswith("--llm-cheap-model="):
            config.llm_cheap_model = arg.split("=", 1)[1]
        elif arg.startswith("--llm-prompt-version="):
            config.llm_prompt_version = arg.split("=", 1)[1]
        elif arg.startswith("--plugins-dir="):
            plugins_dir = arg.split("=", 1)[1]
        elif arg.startswith("--experiment="):
            experiment_file = arg.split("=", 1)[1]
        elif arg.startswith("--analyze="):
            analyze_path = arg.split("=", 1)[1]
        elif arg == "--help" or arg == "-h":
            print(f"cogniarch v{VERSION}")
            print()
            print("Usage: cogniarch [OPTIONS]")
            print()
            print("Options:")
            print("  --agents=N            Number of agents (default: 5)")
            print("  --seed=N              Random seed (default: 42)")
            print("  --ticks=N             Max simulation ticks (default: 5000)")
            print("  --delay=N             Seconds between frames (default: 0.1)")
            print("  --fast                Set delay to 0.01s")
            print("  --headless            No rendering, print summary only")
            print("  --single              Single-agent legacy mode")
            print("  --llm                 Enable LLM-driven decisions")
            print("  --llm-url=URL         LLM endpoint (any OpenAI-compatible URL)")
            print("  --llm-key=KEY         API key for the LLM endpoint")
            print("  --model=NAME          LLM model name (default: opus)")
            print("  --follow=N            Follow agent index N in renderer")
            print("  --record              Enable trajectory recording")
            print(
                "  --dashboard           Auto-generate dashboard after simulation "
                "(requires --record)"
            )
            print(
                "  --viz=PATH            Standalone: load trajectory from PATH, "
                "generate dashboard, exit"
            )
            print("  --serve               Start HTTP server after generating dashboard")
            print(
                "  --architecture=NAME   Cognitive architecture "
                "(reactive/cautious/optimistic/social/dual_process/planning/"
                "metacognitive/adaptive/mimetic/quarantine)"
            )
            print("  --load=PATH           Load from checkpoint")
            print("  --checkpoint=N        Auto-checkpoint every N ticks")
            print("  --tom                 Enable Theory of Mind")
            print("  --evolution           Enable genetic/cultural evolution")
            print("  --coalitions          Enable coalition formation")
            print("  --live                Start live browser dashboard (WebSocket)")
            print("  --live-port=N         Live dashboard port (default: 8001)")
            print("  --language            Enable emergent language system")
            print("  --plugins-dir=PATH    Load plugins from directory")
            print("  --metacognition       Enable metacognitive monitoring (FOK)")
            print("  --cultural            Enable cultural transmission system")
            print("  --effectiveness       Enable effectiveness scoring (Track 2)")
            print("  --threshold-learning  Enable decision threshold learning")
            print("  --llm-cheap-model=N   Fast LLM model name (default: sonnet)")
            print("  --llm-prompt-version=V  Prompt version: v1_minimal|v2_rich")
            print("  --experiment=FILE     Run experiment from YAML config file")
            print("  --analyze=PATH        Analyze trajectory data at PATH")
            print()
            print("Environment variables (override any setting):")
            print("  AUTOCOG_LLM_BASE_URL, AUTOCOG_LLM_API_KEY, AUTOCOG_LLM_MODEL")
            print("  See .env.example for all available variables.")
            sys.exit(0)
        elif arg.startswith("--"):
            print(f"  Warning: unknown argument '{arg}', ignoring")

    # Validate LLM configuration
    if config.llm_strategy_enabled and not config.llm_base_url:
        print("  Error: --llm requires --llm-url (or AUTOCOG_LLM_BASE_URL)")
        sys.exit(1)

    # Normalize LLM URL: strip trailing slash and /v1 suffix
    # (the OpenAI client appends /v1 itself)
    if config.llm_base_url:
        url = config.llm_base_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3].rstrip("/")
        config.llm_base_url = url

    # Standalone visualization mode
    if viz_path:
        from pathlib import Path

        from cogniarch.trajectory.loader import TrajectoryLoader
        from cogniarch.visualization.dashboard import DashboardGenerator

        print(f"  Loading trajectory from {viz_path}...")
        viz_p = Path(viz_path)
        if viz_p.is_dir():
            dataset = TrajectoryLoader.from_run_dir(viz_path)
        else:
            dataset = TrajectoryLoader.from_jsonl(viz_path)
        gen = DashboardGenerator(dataset)

        if viz_p.is_dir():
            output_path = str(viz_p / "dashboard.html")
        else:
            output_path = str(viz_p.parent / "dashboard.html")
        gen.generate(output_path)
        print(f"  Dashboard generated: {output_path}")

        if serve_dashboard:
            from cogniarch.visualization.server import start_server

            print("  Starting server...")
            start_server(output_path)

        sys.exit(0)

    # Load plugins (from --plugins-dir or default 'plugins/' if it exists)
    from cogniarch.plugins.loader import PluginLoader

    plugin_dirs_to_load = []
    if plugins_dir:
        plugin_dirs_to_load.append(plugins_dir)
    else:
        # Auto-discover default plugins directory
        from pathlib import Path

        default_plugins = Path("plugins")
        if default_plugins.is_dir() and any(default_plugins.glob("*.py")):
            plugin_dirs_to_load.append(str(default_plugins))

    if plugin_dirs_to_load:
        stats = PluginLoader.load_all(plugin_dirs_to_load)
        total_loaded = sum(
            stats[k] for k in ["strategies", "actions", "archetypes", "evaluations", "metrics"]
        )
        if total_loaded > 0:
            print(f"  Loaded {total_loaded} plugin components from {plugin_dirs_to_load}")

    # Delegate to experiment runner if specified
    if experiment_file:
        _delegate_experiment(experiment_file)
        sys.exit(0)

    # Delegate to analysis CLI if specified
    if analyze_path:
        _delegate_analyze(analyze_path)
        sys.exit(0)

    # Load from checkpoint if specified
    if checkpoint_path:
        import json

        from cogniarch.errors import SerializationError
        from cogniarch.persistence.checkpoint import CheckpointManager

        checkpoint_mgr = CheckpointManager(config.checkpoint_dir)
        try:
            engine = checkpoint_mgr.load(checkpoint_path)
            print(f"  Loaded checkpoint from {checkpoint_path}")
        except FileNotFoundError as e:
            print(f"  ERROR: Checkpoint file not found: {checkpoint_path}")
            print(f"  Details: {e}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"  ERROR: Checkpoint file is corrupted or invalid JSON: {checkpoint_path}")
            print(f"  Details: {e}")
            sys.exit(1)
        except KeyError as e:
            print(f"  ERROR: Checkpoint file is missing required data: {e}")
            print("  This checkpoint may be from an older version of CogniArch.")
            print("  Try running a fresh simulation instead.")
            sys.exit(1)
        except SerializationError as e:
            print(f"  ERROR: Failed to deserialize checkpoint: {checkpoint_path}")
            print(f"  Details: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"  ERROR: Unexpected error loading checkpoint: {checkpoint_path}")
            print(f"  Details: {e}")
            sys.exit(1)
    else:
        engine = SimulationEngine(config)

    renderer = Renderer()
    renderer.set_follow(follow_idx)

    # Use multi-agent mode by default; --single flag uses legacy mode
    if multi_agent:
        _run_multi_agent(
            engine,
            renderer,
            config,
            tick_delay,
            headless,
            generate_dashboard,
            serve_dashboard,
            live_mode,
            live_port,
        )
    else:
        # Legacy single-agent mode (deprecated, kept for backward compatibility)
        _run_single_agent(engine, renderer, config, tick_delay, headless)


def _run_multi_agent(
    engine: SimulationEngine,
    renderer: Renderer,
    config: SimulationConfig,
    tick_delay: float,
    headless: bool,
    generate_dashboard: bool = False,
    serve_dashboard: bool = False,
    live_mode: bool = False,
    live_port: int | None = None,
) -> None:
    """Run multi-agent simulation."""
    # Setup engine if not loaded from checkpoint
    if engine.state.tick == 0:
        engine.setup_multi_agent()

    print(f"  cogniarch v{VERSION}")
    print(f"  World: {config.world_width}x{config.world_height} | Seed: {config.seed}")
    print(f"  Agents: {engine.registry.count_living} | Max ticks: {config.max_ticks}")
    print(f"  Archetypes: {', '.join(a.profile.archetype for a in engine.agents if a.profile)}")
    if config.default_architecture != "reactive":
        print(f"  Architecture: {config.default_architecture}")
    print()

    # Initialize trajectory recorder if enabled
    recorder = None
    if config.trajectory_recording:
        from cogniarch.trajectory.recorder import TrajectoryRecorder

        recorder = TrajectoryRecorder(output_dir=config.trajectory_output_dir)
        recorder.start_run(engine)
        print(f"  Recording trajectory to {recorder.output_dir}")

    # Initialize checkpoint manager if enabled
    checkpoint_mgr = None
    if config.checkpoint_interval > 0:
        from cogniarch.persistence.checkpoint import CheckpointManager

        checkpoint_mgr = CheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            auto_interval=config.checkpoint_interval,
            max_checkpoints=config.checkpoint_max,
        )
        print(f"  Auto-checkpointing every {config.checkpoint_interval} ticks")

    # Initialize live server if enabled
    live_server = None
    if live_mode:
        from cogniarch.visualization.realtime import LiveServer, tick_to_json

        # Use config default if not overridden via CLI
        port = live_port if live_port is not None else config.live_port
        live_server = LiveServer(host=config.live_host, port=port, open_browser=True)
        live_server.set_engine(engine)
        live_server.start()
        # Wait for server to be ready before starting simulation
        live_server.wait_until_ready(timeout=5.0)

    try:
        while not engine.is_over():
            tick_record = engine.step_all()

            # Record trajectory if enabled
            if recorder:
                recorder.record_tick(engine, tick_record)

            # Broadcast to live dashboard if enabled
            if live_server:
                live_server.broadcast(tick_to_json(engine, tick_record))

            # Auto-checkpoint if enabled
            if checkpoint_mgr:
                saved_path = checkpoint_mgr.auto_checkpoint(engine)
                if saved_path and not headless:
                    print(f"  Checkpoint saved: {saved_path}")

            if not headless:
                renderer.print_multi_frame(engine, tick_record)
                time.sleep(tick_delay)
            elif live_server:
                # In headless+live mode, throttle so clients can receive frames
                time.sleep(0.05)

        # Final output
        if not headless:
            renderer.print_multi_frame(engine)

        renderer.print_multi_summary(engine)

        # Print performance summary if available
        if engine._perf_monitor is not None:
            summary = engine._perf_monitor.summary
            if summary:
                print()
                print("Performance:")
                avg_tick = summary.get("avg_tick_ms", 0)
                slowest = summary.get("slowest_tick_ms", 0)
                print(f"  Avg tick: {avg_tick:.1f}ms | Slowest: {slowest:.1f}ms")

                strategy_breakdown = summary.get("strategy_breakdown", {})
                if strategy_breakdown:
                    total_strategy_ms = sum(s["total_ms"] for s in strategy_breakdown.values())
                    breakdown_str = " | ".join(
                        f"{name} {s['total_ms'] / total_strategy_ms * 100:.0f}%"
                        for name, s in sorted(
                            strategy_breakdown.items(), key=lambda x: x[1]["total_ms"], reverse=True
                        )[:3]  # Top 3
                    )
                    print(f"  Strategy breakdown: {breakdown_str}")

                llm_calls = summary.get("llm_calls", 0)
                llm_avg = summary.get("llm_avg_ms", 0)
                llm_failures = summary.get("llm_parse_failures", 0)
                if llm_calls > 0:
                    print(
                        f"  LLM: {llm_calls} calls, avg {llm_avg:.0f}ms, "
                        f"{llm_failures} parse failures"
                    )

    except KeyboardInterrupt:
        print(f"\n  Stopped at tick {engine.state.tick}")
        renderer.print_multi_summary(engine)

    finally:
        # Stop live server
        if live_server:
            live_server.stop()

        # Finalize trajectory recording
        if recorder:
            recorder.end_run(engine)
            print(f"  Trajectory saved to {recorder.output_dir / 'trajectory.jsonl'}")

            # Generate dashboard if requested
            if generate_dashboard:
                from cogniarch.trajectory.loader import TrajectoryLoader
                from cogniarch.visualization.dashboard import DashboardGenerator

                print("  Generating dashboard...")
                dataset = TrajectoryLoader.from_jsonl(str(recorder.output_dir / "trajectory.jsonl"))
                gen = DashboardGenerator(dataset)
                output_path = str(recorder.output_dir / "dashboard.html")
                gen.generate(output_path)
                print(f"  Dashboard: {output_path}")

                if serve_dashboard:
                    from cogniarch.visualization.server import start_server

                    print("  Starting server...")
                    start_server(output_path)


def _run_single_agent(
    engine: SimulationEngine,
    renderer: Renderer,
    config: SimulationConfig,
    tick_delay: float,
    headless: bool,
) -> None:
    """Run single-agent simulation (backward compatible)."""
    engine.setup_legacy_mode()
    brain = HardcodedCognitiveLoop()

    print(
        f"  cogniarch v{VERSION} | World {config.world_width}x{config.world_height} | "
        f"Seed {config.seed}"
    )
    print(f"  Max ticks: {config.max_ticks} | Tick delay: {tick_delay}s")
    print()

    try:
        while not engine.is_over():
            action = brain.decide(engine)
            engine.step(action)

            if not headless:
                renderer.print_frame(engine)
                time.sleep(tick_delay)

        if not headless:
            renderer.print_frame(engine)

        if engine.agent and engine.agent.needs.is_alive():
            renderer.print_complete(engine)
        else:
            renderer.print_death(engine)

    except KeyboardInterrupt:
        print(f"\n  Stopped at tick {engine.state.tick}")
        if not headless:
            renderer.print_frame(engine)


if __name__ == "__main__":
    main()
