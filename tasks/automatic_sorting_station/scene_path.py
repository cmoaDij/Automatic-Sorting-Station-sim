"""Print the editable Isaac Sim scene path for a station version and layout."""

import argparse
from simulation.versions import SCENES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=tuple(SCENES))
    parser.add_argument("layout", nargs="?")
    args = parser.parse_args()
    layouts = SCENES[args.version]
    name = args.layout or next(iter(layouts))
    if name not in layouts:
        parser.error(f"{args.version} layouts: {', '.join(layouts)}")
    print(layouts[name].resolve(strict=True))
