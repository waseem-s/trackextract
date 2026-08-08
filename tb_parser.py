#!/usr/bin/env python3
"""Parse Telemetry application .tb track-boundary files.

The format was reconstructed from Telemetry.jar.  A .tb file consists of an
80-byte obfuscated header followed by 20-byte binary point records.  The first
record is an application sentinel and is not part of the returned point list.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TextIO


HEADER_SIZE = 80
RECORD_SIZE = 20
JAVA_CHUNK_SIZE = 24_000
SENTINEL_DISTANCE = 42.42


class TbFormatError(ValueError):
    """Raised when a file does not conform to the .tb format."""


@dataclass(frozen=True)
class TbHeader:
    display_name: str
    mode: int
    float_selectors: tuple[int, int, int, int]
    integrity_seed: int
    unknown_u16_56_57: int
    record_count: int
    point_count: int
    raw_header_hex: str


@dataclass(frozen=True)
class TbPoint:
    record_index: int
    lap_distance: float
    x: float
    y: float
    z: float
    drs: bool
    sector: int
    reserved_flag: bool
    guard_sum: int
    is_sentinel: bool = False


@dataclass(frozen=True)
class TbFile:
    path: str
    header: TbHeader
    sentinel: TbPoint
    points: tuple[TbPoint, ...]


def _signed_byte(value: int) -> int:
    return value if value < 0x80 else value - 0x100


def _heap_permutations() -> tuple[tuple[int, int, int, int], ...]:
    """Generate the 24 byte orders in the same Heap-algorithm order as Java."""
    values = [0, 1, 2, 3]
    counters = [0, 0, 0, 0]
    result = [tuple(values)]
    index = 0
    while index < len(values):
        if counters[index] < index:
            swap_at = 0 if index % 2 == 0 else counters[index]
            values[swap_at], values[index] = values[index], values[swap_at]
            result.append(tuple(values))
            counters[index] += 1
            index = 0
        else:
            counters[index] = 0
            index += 1
    return tuple(result)


FLOAT_PERMUTATIONS = _heap_permutations()


def _decode_float(record: bytes, start: int, selector: int) -> float:
    order = FLOAT_PERMUTATIONS[selector]
    raw = bytes(record[start + offset] for offset in order)
    return struct.unpack("<f", raw)[0]


def _decode_name(header: bytes, strict: bool) -> str:
    name_length = _signed_byte(header[11]) + 11
    if not 0 <= name_length <= HEADER_SIZE - 13:
        raise TbFormatError(f"invalid decoded header name length: {name_length}")
    name_bytes = bytes(
        (_signed_byte(value) + 11) & 0xFF
        for value in header[13 : 13 + name_length]
    )
    try:
        return name_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        if strict:
            raise TbFormatError("header name is not valid UTF-8") from exc
        return name_bytes.decode("utf-8", errors="replace")


def _decode_point(
    record: bytes,
    selectors: Sequence[int],
    record_index: int,
    chunk_guard_base: int,
) -> TbPoint:
    # The Java constructor's XZY mode consumes the floats as distance, X, Z, Y.
    distance = _decode_float(record, 1, selectors[0])
    x = _decode_float(record, 5, selectors[1])
    z = _decode_float(record, 10, selectors[2])
    y = _decode_float(record, 14, selectors[3])
    flags = record[19]
    return TbPoint(
        record_index=record_index,
        lap_distance=distance,
        x=x,
        y=y,
        z=z,
        drs=bool(flags & 0x80),
        sector=flags & 0x3F,
        reserved_flag=bool(flags & 0x40),
        guard_sum=chunk_guard_base + _signed_byte(record[18]),
        is_sentinel=record_index == 0,
    )


def parse_tb(path: str | Path, *, strict: bool = True) -> TbFile:
    """Parse one .tb file, returning its header, sentinel, and usable points."""
    source = Path(path)
    data = source.read_bytes()
    if len(data) < HEADER_SIZE + RECORD_SIZE:
        raise TbFormatError(
            f"{source}: file is too short ({len(data)} bytes; need at least 100)"
        )

    payload_size = len(data) - HEADER_SIZE
    if payload_size % RECORD_SIZE:
        raise TbFormatError(
            f"{source}: payload is not divisible by {RECORD_SIZE} bytes"
        )

    raw_header = data[:HEADER_SIZE]
    selectors = tuple(_signed_byte(raw_header[offset]) - 11 for offset in (3, 5, 7, 9))
    if any(selector < 0 or selector >= len(FLOAT_PERMUTATIONS) for selector in selectors):
        raise TbFormatError(f"{source}: invalid float selector(s): {selectors}")

    record_count = payload_size // RECORD_SIZE
    mode = _signed_byte(raw_header[1]) - 83
    integrity_seed = sum(_signed_byte(raw_header[offset]) - 83 for offset in (0, 2, 4, 6, 8))
    unknown_u16 = (
        ((_signed_byte(raw_header[56]) - 83) & 0xFF) << 8
    ) | ((_signed_byte(raw_header[57]) - 83) & 0xFF)

    decoded: list[TbPoint] = []
    payload = data[HEADER_SIZE:]
    global_index = 0
    for chunk_start in range(0, len(payload), JAVA_CHUNK_SIZE):
        chunk = payload[chunk_start : chunk_start + JAVA_CHUNK_SIZE]
        if len(chunk) % RECORD_SIZE:
            raise TbFormatError(
                f"{source}: Java-sized chunk at {chunk_start} has an invalid length"
            )
        chunk_guard_base = _signed_byte(chunk[0]) + _signed_byte(chunk[9])
        for record_start in range(0, len(chunk), RECORD_SIZE):
            record = chunk[record_start : record_start + RECORD_SIZE]
            point = _decode_point(record, selectors, global_index, chunk_guard_base)
            if strict:
                values = (point.lap_distance, point.x, point.y, point.z)
                if not all(math.isfinite(value) for value in values):
                    raise TbFormatError(
                        f"{source}: record {global_index} contains a non-finite float"
                    )
                if global_index > 0 and point.guard_sum < 0:
                    raise TbFormatError(
                        f"{source}: record {global_index} failed its guard check"
                    )
            decoded.append(point)
            global_index += 1

    sentinel = decoded[0]
    if strict and not math.isclose(
        sentinel.lap_distance, SENTINEL_DISTANCE, rel_tol=0.0, abs_tol=0.001
    ):
        raise TbFormatError(
            f"{source}: unexpected sentinel distance {sentinel.lap_distance!r}"
        )

    points = tuple(decoded[1:])
    header = TbHeader(
        display_name=_decode_name(raw_header, strict),
        mode=mode,
        float_selectors=selectors,  # type: ignore[arg-type]
        integrity_seed=integrity_seed,
        unknown_u16_56_57=unknown_u16,
        record_count=record_count,
        point_count=len(points),
        raw_header_hex=raw_header.hex(),
    )
    return TbFile(str(source), header, sentinel, points)


def _iter_input_files(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    if not path.is_dir():
        raise FileNotFoundError(path)
    yield from sorted(
        (candidate for candidate in path.rglob("*") if candidate.is_file() and candidate.suffix.lower() == ".tb"),
        key=lambda candidate: str(candidate).lower(),
    )


def _selected_points(parsed: TbFile, include_sentinel: bool) -> Iterable[TbPoint]:
    if include_sentinel:
        yield parsed.sentinel
    yield from parsed.points


def _point_dict(point: TbPoint) -> dict[str, object]:
    return asdict(point)


def _write_csv(parsed: TbFile, output: TextIO, include_sentinel: bool) -> None:
    fieldnames = [field.name for field in TbPoint.__dataclass_fields__.values()]
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for point in _selected_points(parsed, include_sentinel):
        writer.writerow(_point_dict(point))


def _json_object(parsed: TbFile, include_sentinel: bool) -> dict[str, object]:
    return {
        "path": parsed.path,
        "header": asdict(parsed.header),
        "sentinel": _point_dict(parsed.sentinel),
        "points": [
            _point_dict(point)
            for point in _selected_points(parsed, include_sentinel)
            if not point.is_sentinel
        ],
    }


def _summary(parsed: TbFile) -> str:
    sectors = sorted({point.sector for point in parsed.points})
    drs_points = sum(point.drs for point in parsed.points)
    max_distance = max((point.lap_distance for point in parsed.points), default=float("nan"))
    return (
        f"{parsed.path}: name={parsed.header.display_name!r}, "
        f"points={parsed.header.point_count}, max_distance={max_distance:.3f}, "
        f"sectors={sectors}, drs_points={drs_points}, "
        f"selectors={list(parsed.header.float_selectors)}"
    )


def _output_path(
    source: Path,
    input_root: Path,
    output: Path,
    extension: str,
    multiple: bool,
) -> Path:
    if multiple or input_root.is_dir() or output.is_dir():
        relative = source.relative_to(input_root) if input_root.is_dir() else Path(source.name)
        return (output / relative).with_suffix(extension)
    return output


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse Telemetry.jar .tb track-boundary files."
    )
    parser.add_argument("input", type=Path, help="a .tb file or directory searched recursively")
    parser.add_argument(
        "--format",
        choices=("summary", "csv", "json"),
        default="summary",
        help="output format (default: summary)",
    )
    parser.add_argument("-o", "--output", type=Path, help="output file or directory")
    parser.add_argument(
        "--include-sentinel",
        action="store_true",
        help="include the Java-only first record in CSV output",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="allow failed guards, non-finite values, and an unfamiliar sentinel",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing CSV/JSON files",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    input_path: Path = args.input
    files = list(_iter_input_files(input_path))
    if not files:
        raise TbFormatError(f"{input_path}: no .tb files found")

    if args.format == "summary":
        if args.output:
            raise TbFormatError("--output is only supported with --format csv or json")
        for source in files:
            print(_summary(parse_tb(source, strict=not args.no_strict)))
        return 0

    if len(files) > 1 and args.output is None:
        raise TbFormatError("directory conversion requires --output DIRECTORY")

    extension = f".{args.format}"
    for source in files:
        parsed = parse_tb(source, strict=not args.no_strict)
        if args.output is None:
            if args.format == "csv":
                _write_csv(parsed, sys.stdout, args.include_sentinel)
            else:
                json.dump(_json_object(parsed, args.include_sentinel), sys.stdout, indent=2)
                sys.stdout.write("\n")
            continue

        destination = _output_path(
            source, input_path, args.output, extension, len(files) > 1
        )
        if destination.exists() and not args.force:
            raise FileExistsError(f"{destination} already exists (use --force)")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as output_file:
            if args.format == "csv":
                _write_csv(parsed, output_file, args.include_sentinel)
            else:
                json.dump(
                    _json_object(parsed, args.include_sentinel),
                    output_file,
                    indent=2,
                )
                output_file.write("\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TbFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
