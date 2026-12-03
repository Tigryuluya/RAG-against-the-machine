import re

if __name__ == "__main__":
    text = " dog 123 World cat"

    result = re.search(r"\s+", text)

    print(f"'{result.group()}'")