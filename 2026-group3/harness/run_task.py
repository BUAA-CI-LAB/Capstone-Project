"""Desktop stage entry point; run_d01 remains a compatible historical alias."""
from .run_d01 import main


if __name__ == '__main__':
    raise SystemExit(main())
