"""CLI: python -m app.cli "your question" """
import json
import sys

from .assistant import EnergyAssistant


def main():
    if len(sys.argv) < 2:
        print("usage: python -m app.cli \"question\"")
        raise SystemExit(2)
    result = EnergyAssistant().ask(" ".join(sys.argv[1:]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
