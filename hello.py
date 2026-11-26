import argparse
import json
import platform


def main():
    parser = argparse.ArgumentParser(description="Print a greeting.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="include system information as JSON",
    )
    args = parser.parse_args()

    message = "Hello, world!"
    if args.json:
        info = {
            "message": message,
            "hostname": platform.node(),
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
        }
        print(json.dumps(info))
    else:
        print(message)


if __name__ == "__main__":
    main()
