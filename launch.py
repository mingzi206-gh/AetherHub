"""Launcher entrypoint forwarding directly to the standalone AetherHub desktop app."""
from desktop import main

if __name__ == '__main__':
    raise SystemExit(main())
