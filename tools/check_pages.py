"""Check the static Pages guides against the native argument and HTTP parsers."""

import re
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def check_coverage(name, expected, actual):
    missing = expected - actual
    if missing:
        raise SystemExit(f"{name} missing from reference: {sorted(missing)}")
    print(f"{name}: {len(expected)} covered")


def headings(page):
    return " ".join(re.findall(r'<th scope="row"><code>(.*?)</code>', page))


def main():
    for path in DOCS.glob("*.html"):
        for link in re.findall(r'(?:href|src)="(.*?)"', read(path)):
            url = urlsplit(link)
            if url.scheme:
                continue
            target = path.parent / url.path if url.path else path
            if (not target.is_file() or
                    (url.fragment and f'id="{url.fragment}"' not in read(target))):
                raise SystemExit(f"Broken link in {path.name}: {link}")

    args = read("src/trellis_args.cpp")
    flags = set(re.findall(r'\ba\s*==\s*"(-[a-z0-9-]+)"', args))
    cli = headings(read("docs/cli.html"))
    documented = set(re.findall(r'(?<!\S)--?[a-z][a-z0-9-]*', cli))
    check_coverage("Generation and startup flags", flags, documented)
    for name in ("print_cli", "post_replay"):
        flags = set(re.findall(r'"(--[a-z0-9-]+)"', read(f"src/{name}.cpp")))
        check_coverage(name, flags, documented)

    server = read("src/trellis-server.cpp")
    fields = set(re.findall(
        r'(?:req\.(?:has_file|get_file_value)\(|name\s*==\s*|field\()"([a-z0-9_]+)"',
        server))
    # Camera settings and edit switches are parsed through lists of field names.
    fields.update(re.findall(r'(?:\{|make_pair\()"(edit_\w+|fov|mesh_scale|extend_pixel)"', server))
    api = headings(read("docs/server.html"))
    check_coverage("Multipart fields", fields, set(api.split()))
    routes = set()
    for method, route in re.findall(r'svr\.(Post|Get|Delete|Options)\((?:R)?"([^"]+)"', server):
        if route.startswith("("):
            route = route[1:-1].replace(r"([\w-]+)", "{id}").replace(".*", "*")
        routes.add(method.upper() + " " + route)
    check_coverage("Routes", routes, set(re.findall(r'<th scope="row"><code>(.*?)</code>', read("docs/server.html"))))


if __name__ == "__main__":
    main()
