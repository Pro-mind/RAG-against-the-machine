
"""Entry point: uv run python -m src <command> [options]."""

def main() -> None:
    """Expose the RagCLI class through Python Fire."""
    import fire
    from .cli import RagCLI

    fire.Fire(RagCLI)


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"Error : {e}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")