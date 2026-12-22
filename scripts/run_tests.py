from __future__ import annotations

import pathlib
import sys
import unittest


def bootstrap_paths(root: pathlib.Path) -> None:
    pkgs_dir = root / "packages"
    if pkgs_dir.is_dir():
        for pkg in sorted(pkgs_dir.iterdir()):
            src = pkg / "src"
            if src.is_dir():
                text = str(src)
                if text not in sys.path:
                    sys.path.insert(0, text)


def main(argv: list[str] | None = None) -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    bootstrap_paths(root)
    args = list(sys.argv[1:] if argv is None else argv)
    tests_dir = root / "tests"
    loader = unittest.TestLoader()
    if args:
        suite = unittest.TestSuite()
        for item in args:
            target = pathlib.Path(item)
            if not target.is_absolute():
                target = root / target
            if target.is_file():
                suite.addTests(loader.discover(str(target.parent), pattern=target.name))
            else:
                suite.addTests(loader.loadTestsFromName(item))
    else:
        suite = loader.discover(str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
