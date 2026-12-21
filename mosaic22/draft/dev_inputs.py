"""Deterministic open development prompts, independent of confirmation IDs."""
TOPICS = (
    "clock drift", "lattice walk", "ledger corrections", "river gauges", "seed storage",
    "library indexing", "cargo manifests", "derivative exercises", "queue arrivals",
    "reversible puzzles", "garden irrigation", "album timestamps", "warehouse stocks",
    "recipe conversions", "solar panels",
)


def make(family):
    if type(family) is not int or not 0 <= family < len(TOPICS):
        raise ValueError("Unbound development family")
    title = TOPICS[family]
    if family in {0, 3, 6, 11, 12}:
        body = (
            "-- " + title + "\n" + "\n".join(
                f"INSERT INTO events VALUES ({i}, '{title} {i % 23}', {(i * 37 + family) % 823});"
                for i in range(600)
            )
        )
    elif family in {1, 4, 7, 9, 13}:
        body = (
            "# " + title + "\n" + "\n".join(
                f"series_{i} = [{i}, {(i * 3 + family) % 71}, {i * i % 97}]  # {title}"
                for i in range(600)
            )
        )
    else:
        body = "\n".join(
            f"Record {i} in the {title} notebook gives observation {i * 17 % 911}. "
            f"The running label is {chr(65 + (i + family) % 17)}. Compare it with entry {(i * 31) % 503}."
            for i in range(600)
        )
    return body
