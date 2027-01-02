"""MarketCheck CLI — validate OHLCV market data files."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer

from marketcheck.engine.aggregator import aggregate
from marketcheck.engine.runner import run_validation
from marketcheck.ingestion.canonicalize import to_canonical
from marketcheck.ingestion.loaders import load_csv, load_parquet
from marketcheck.models.config import ValidationConfig
from marketcheck.models.config_file import ConfigError, load_config
from marketcheck.models.enums import Status
from marketcheck.reporting.json_report import render_json
from marketcheck.reporting.text_report import render_text

# Validation failure (1) is distinct from tool failure (2) so CI can tell bad data
# from a broken run. Click already uses 2 for usage errors.
_COLOR_CHOICES = ("auto", "always", "never")

EXIT_OK = 0
EXIT_VALIDATION_FAILED = 1
EXIT_TOOL_ERROR = 2

app = typer.Typer(
    name="marketcheck",
    help="Validate historical US-equity OHLCV market data.",
    add_completion=False,
)


@app.command()
def validate(
    file: Annotated[Path, typer.Argument(help="Path to a CSV or Parquet file to validate.")],
    format: Annotated[str, typer.Option("--format", "-f", help="Output format.")] = "text",
    strict: Annotated[bool, typer.Option("--strict", help="Treat warnings as failures.")] = False,
    config: Annotated[
        Optional[Path], typer.Option("--config", "-c", help="Path to config file.")
    ] = None,
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Write report to file.")
    ] = None,
    color: Annotated[
        str,
        typer.Option("--color", help="Colourise output: auto, always, or never."),
    ] = "auto",
) -> None:
    """Validate an OHLCV data file and produce a quality report."""
    # Reject unknown values rather than silently ignoring the flag.
    if color not in _COLOR_CHOICES:
        typer.echo(
            f"Error: invalid --color value: {color!r} "
            f"(choose from {', '.join(_COLOR_CHOICES)})",
            err=True,
        )
        raise typer.Exit(code=EXIT_TOOL_ERROR)

    # Resolve the file
    if not file.exists():
        typer.echo(f"Error: file not found: {file}", err=True)
        raise typer.Exit(code=EXIT_TOOL_ERROR)

    # Load data
    suffix = file.suffix.lower()
    if suffix not in (".csv", ".parquet", ".pq"):
        typer.echo(f"Error: unsupported file type: {suffix}", err=True)
        raise typer.Exit(code=EXIT_TOOL_ERROR)

    # An unreadable file is a tool error, not a validation failure.
    try:
        if suffix == ".csv":
            df = load_csv(file)
        else:
            df = load_parquet(file)
        dataset = to_canonical(df, source_path=file)
    except Exception as exc:  # noqa: BLE001 - surface any read/parse failure cleanly
        typer.echo(f"Error: could not read {file}: {exc}", err=True)
        raise typer.Exit(code=EXIT_TOOL_ERROR) from exc

    # CLI flags override the config file.
    if config is not None:
        try:
            validation_config = load_config(config)
        except ConfigError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=EXIT_TOOL_ERROR) from exc
    else:
        validation_config = ValidationConfig()

    validation_config = validation_config.model_copy(
        update={
            "strict": strict,
            "output_format": format,
            "output_path": output,
        }
    )

    # Run validation
    results = run_validation(dataset, config=validation_config)

    # Aggregate
    summary = aggregate(results, dataset)

    # Decide whether to colourise flag, then render
    if color == "never":
        use_color = False
    elif color == "always":
        use_color = True
    else:
        use_color = output is None and sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    # Render report. JSON is a machine contract and is never colourised.
    if format == "json":
        report = render_json(summary)
    else:
        report = render_text(summary, color=use_color)

    # Output
    if output:
        output.write_text(report, encoding="utf-8")
        typer.echo(f"Report written to {output}")
    else:
        # Stop Click stripping the codes when `--color always` is used in a pipe.
        typer.echo(report, color=use_color or None)

    # Warnings need human judgement, so they only fail the run under --strict.
    if summary.overall_status == Status.FAIL:
        raise typer.Exit(code=EXIT_VALIDATION_FAILED)
    if strict and summary.overall_status == Status.WARN:
        typer.echo(
            "Failing because --strict treats warnings as failures.", err=True
        )
        raise typer.Exit(code=EXIT_VALIDATION_FAILED)


if __name__ == "__main__":
    app()
