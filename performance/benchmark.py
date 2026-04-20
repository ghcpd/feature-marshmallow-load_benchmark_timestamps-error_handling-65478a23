"""Simple benchmark for marshmallow serialization of a moderately complex object.

Uses the `timeit` module to benchmark serializing an object through marshmallow.
Supports dump (serialization), load (deserialization), and round-trip benchmarking
modes with configurable timestamp formats including pre-epoch timestamps.
"""

# ruff: noqa: A002, T201
import argparse
import cProfile
import datetime
import gc
import json
import statistics
import timeit

from marshmallow import Schema, ValidationError, fields, post_dump, pre_load


# Custom validator
def must_not_be_blank(data):
    if not data:
        raise ValidationError("Data not provided.")


class AuthorSchema(Schema):
    id = fields.Int(dump_only=True)
    first = fields.Str()
    last = fields.Str()
    book_count = fields.Float()
    age = fields.Float()
    address = fields.Str()
    full_name = fields.Method("get_full_name")

    def get_full_name(self, author):
        return f"{author.last}, {author.first}"


class QuoteSchema(Schema):
    id = fields.Int(dump_only=True)
    author = fields.Nested(AuthorSchema, validate=must_not_be_blank)
    content = fields.Str(required=True, validate=must_not_be_blank)
    posted_at = fields.DateTime(dump_only=True)
    book_name = fields.Str()
    page_number = fields.Float()
    line_number = fields.Float()
    col_number = fields.Float()

    @post_dump
    def add_full_name(self, data, **kwargs):
        data["author_full"] = "{}, {}".format(
            data["author"]["last"], data["author"]["first"]
        )
        return data


class TimestampQuoteSchema(Schema):
    """Schema variant using POSIX timestamp format for DateTime fields.

    Supports pre-epoch timestamps for historical data benchmarking.
    """

    id = fields.Int(dump_only=True)
    author = fields.Nested(AuthorSchema, validate=must_not_be_blank)
    content = fields.Str(required=True, validate=must_not_be_blank)
    posted_at = fields.DateTime(format="timestamp", dump_only=True)
    book_name = fields.Str()
    page_number = fields.Float()
    line_number = fields.Float()
    col_number = fields.Float()

    @post_dump
    def add_full_name(self, data, **kwargs):
        data["author_full"] = "{}, {}".format(
            data["author"]["last"], data["author"]["first"]
        )
        return data


class LoadAuthorSchema(Schema):
    """Schema for load (deserialization) benchmarking."""

    id = fields.Int()
    first = fields.Str()
    last = fields.Str()
    book_count = fields.Float()
    age = fields.Float()
    address = fields.Str()


class LoadQuoteSchema(Schema):
    """Schema for load (deserialization) benchmarking."""

    id = fields.Int()
    author = fields.Nested(LoadAuthorSchema, validate=must_not_be_blank)
    content = fields.Str(required=True, validate=must_not_be_blank)
    posted_at = fields.DateTime()
    book_name = fields.Str()
    page_number = fields.Float()
    line_number = fields.Float()
    col_number = fields.Float()

    @pre_load
    def strip_computed_fields(self, data, **kwargs):
        """Remove computed fields before loading."""
        data.pop("author_full", None)
        data.pop("full_name", None)
        if "author" in data:
            data["author"].pop("full_name", None)
        return data


class Author:
    def __init__(self, id, first, last, book_count, age, address):
        self.id = id
        self.first = first
        self.last = last
        self.book_count = book_count
        self.age = age
        self.address = address


class Quote:
    def __init__(
        self,
        id,
        author,
        content,
        posted_at,
        book_name,
        page_number,
        line_number,
        col_number,
    ):
        self.id = id
        self.author = author
        self.content = content
        self.posted_at = posted_at
        self.book_name = book_name
        self.page_number = page_number
        self.line_number = line_number
        self.col_number = col_number


def run_timeit(quotes, iterations, repeat, *, profile=False):
    quotes_schema = QuoteSchema(many=True)
    if profile:
        profile = cProfile.Profile()
        profile.enable()

    gc.collect()
    best = min(
        timeit.repeat(
            lambda: quotes_schema.dump(quotes),
            "gc.enable()",
            number=iterations,
            repeat=repeat,
        )
    )
    if profile:
        profile.disable()
        profile.dump_stats("marshmallow.pprof")

    return best * 1e6 / iterations / len(quotes)


def run_load_timeit(dict_data, iterations, repeat, *, profile=False):
    """Benchmark deserialization (load) performance."""
    load_schema = LoadQuoteSchema(many=True)
    if profile:
        profile = cProfile.Profile()
        profile.enable()

    gc.collect()
    best = min(
        timeit.repeat(
            lambda: load_schema.load(dict_data),
            "gc.enable()",
            number=iterations,
            repeat=repeat,
        )
    )
    if profile:
        profile.disable()
        profile.dump_stats("marshmallow_load.pprof")

    return best * 1e6 / iterations / len(dict_data)


def run_roundtrip_timeit(quotes, iterations, repeat):
    """Benchmark full round-trip: dump then load."""
    dump_schema = QuoteSchema(many=True)
    load_schema = LoadQuoteSchema(many=True)

    gc.collect()
    best = min(
        timeit.repeat(
            lambda: load_schema.load(dump_schema.dump(quotes)),
            "gc.enable()",
            number=iterations,
            repeat=repeat,
        )
    )
    return best * 1e6 / iterations / len(quotes)


def generate_load_data(quotes, timestamp_format=False):
    """Generate dict data for load benchmarking from dump output."""
    if timestamp_format:
        schema = TimestampQuoteSchema(many=True)
    else:
        schema = QuoteSchema(many=True)
    return schema.dump(quotes)


def collect_timing_samples(run_func, *args, samples=5):
    """Collect multiple timing samples for statistical analysis."""
    results = [run_func(*args) for _ in range(samples)]
    return {
        "min": min(results),
        "max": max(results),
        "mean": statistics.mean(results),
        "median": statistics.median(results),
        "stdev": statistics.stdev(results) if len(results) > 1 else 0.0,
    }


def format_results_table(results):
    """Format benchmark results as a readable table."""
    header = f"{'Mode':<15} {'Min':>10} {'Mean':>10} {'Median':>10} {'Stdev':>10}"
    separator = "-" * len(header)
    lines = [header, separator]
    for mode, stats in results.items():
        lines.append(
            f"{mode:<15} {stats['min']:>10.2f} {stats['mean']:>10.2f} "
            f"{stats['median']:>10.2f} {stats['stdev']:>10.2f}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Runs a benchmark of Marshmallow.")
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Number of iterations to run per test.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Number of times to repeat the performance test.  The minimum will "
        "be used.",
    )
    parser.add_argument(
        "--object-count", type=int, default=20, help="Number of objects to dump."
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Whether or not to profile marshmallow while running the benchmark.",
    )
    parser.add_argument(
        "--mode",
        choices=["dump", "load", "both", "round-trip"],
        default="dump",
        help="Benchmark mode: dump (serialization), load (deserialization), "
        "both (dump and load separately), or round-trip (dump then load).",
    )
    parser.add_argument(
        "--timestamp-format",
        action="store_true",
        help="Use POSIX timestamp format for DateTime fields instead of ISO format. "
        "Supports pre-epoch timestamps for historical data benchmarking.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Output results in JSON format for machine-readable processing.",
    )
    args = parser.parse_args()

    # Generate historical and modern timestamps for comprehensive benchmarking
    base_timestamps = [
        datetime.datetime(2019, 7, 4, tzinfo=datetime.timezone.utc),
        datetime.datetime(1999, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc),
        datetime.datetime(2024, 1, 15, 12, 30, 0, tzinfo=datetime.timezone.utc),
    ]

    if args.timestamp_format:
        # Include pre-epoch timestamps when using timestamp format
        base_timestamps.extend([
            datetime.datetime(1960, 6, 15, 8, 0, 0, tzinfo=datetime.timezone.utc),
            datetime.datetime(1945, 9, 2, 12, 0, 0, tzinfo=datetime.timezone.utc),
        ])

    quotes = [
        Quote(
            i,
            Author(i, "Foo", "Bar", 42, 66, "123 Fake St"),
            "Hello World",
            base_timestamps[i % len(base_timestamps)],
            "The World",
            34,
            3,
            70,
        )
        for i in range(args.object_count)
    ]

    results = {}

    if args.mode in ("dump", "both"):
        dump_result = run_timeit(
            quotes, args.iterations, args.repeat, profile=args.profile
        )
        results["dump"] = {"min": dump_result}
        if not args.json_output:
            print(f"Dump Benchmark: {dump_result:.2f} usec/dump")

    if args.mode in ("load", "both"):
        dict_data = generate_load_data(
            quotes, timestamp_format=args.timestamp_format
        )
        load_result = run_load_timeit(
            dict_data, args.iterations, args.repeat, profile=args.profile
        )
        results["load"] = {"min": load_result}
        if not args.json_output:
            print(f"Load Benchmark: {load_result:.2f} usec/load")

    if args.mode == "round-trip":
        rt_result = run_roundtrip_timeit(quotes, args.iterations, args.repeat)
        results["round-trip"] = {"min": rt_result}
        if not args.json_output:
            print(f"Round-trip Benchmark: {rt_result:.2f} usec/round-trip")

    if args.mode == "dump" and not args.json_output and "dump" not in results:
        # Backward-compatible default output
        result = run_timeit(
            quotes, args.iterations, args.repeat, profile=args.profile
        )
        print(f"Benchmark Result: {result:.2f} usec/dump")

    if args.json_output:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
