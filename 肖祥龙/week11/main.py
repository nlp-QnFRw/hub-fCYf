"""Week 11 的命令行入口。"""

if __package__:
    from .harness import main as run_harness
else:
    from harness import main as run_harness


def main() -> int:
    return run_harness(interactive=True)


if __name__ == "__main__":
    raise SystemExit(main())
