# Telemetry `.tb` format

This describes the binary track-boundary format used by the bundled
`Telemetry.jar`. The findings were checked against every decrypted `.tb` file
currently in `tracks_a2`.

## What a `.tb` file contains

A file stores a display name and an ordered series of track points. Each usable
point contains:

- lap distance
- world-space X, Y, and Z coordinates
- a DRS boolean
- a sector number

The file does not identify whether the points are an inner boundary, outer
boundary, or pit lane. That meaning comes from the filename, such as
`*_inner_boundaries.tb`, `*_boundaries.tb`, or `*_pitlane.tb`.

`.tbz` files are encrypted archive wrappers. They must be decrypted/extracted
to `.tb` before using this parser.

## Container layout

| Offset | Size | Meaning |
| ---: | ---: | --- |
| `0` | 80 | obfuscated header |
| `80` | `20 * N` | fixed-width point records |

The Java reader processes at most 24,000 payload bytes at a time, or 1,200
records. The first record in the entire file is a sentinel and is discarded by
the application. In the current AMS2 corpus its decoded lap distance is always
approximately `42.42`.

## Header

Java `byte` arithmetic is signed. In the expressions below, `s8(b)` means an
unsigned byte value is converted to the range `-128..127` first.

| Offset(s) | Decoding | Meaning |
| ---: | --- | --- |
| `0,2,4,6,8` | sum of `s8(b) - 83` | diagnostic/integrity seed |
| `1` | `s8(b) - 83` | coordinate mode/version; observed value is `1` |
| `3,5,7,9` | `s8(b) - 11` | four float byte-order selectors, each `0..23` |
| `11` | `s8(b) + 11` | display-name byte length |
| `13...` | `(s8(b) + 11) & 0xff`, then UTF-8 | display name |
| `56,57` | subtract 83 and pack as a 16-bit value | unknown/validation field |

The remainder of the header appears to be obfuscation or padding. The parser
retains the complete raw header as hex for future analysis.

Each float selector chooses one of the 24 permutations of four byte positions.
The permutation table is generated from `[0,1,2,3]` by the same iterative
Heap's algorithm used in the Java application. Once reordered, the bytes are an
IEEE-754 little-endian single-precision float.

## Point record

Each record is 20 bytes:

| Record offset | Size | Meaning |
| ---: | ---: | --- |
| `0` | 1 | chunk guard byte |
| `1` | 4 | lap distance, reordered by header selector 0 |
| `5` | 4 | X, reordered by selector 1 |
| `9` | 1 | chunk guard byte |
| `10` | 4 | Z, reordered by selector 2 |
| `14` | 4 | Y, reordered by selector 3 |
| `18` | 1 | record guard byte |
| `19` | 1 | packed flags |

Flags at offset 19:

- bit 7 (`0x80`): DRS
- bit 6 (`0x40`): reserved
- bits 0-5 (`0x3f`): sector

For each 24,000-byte chunk, the application adds the signed values of chunk
bytes 0 and 9 to the signed byte at record offset 18. It accepts a usable point
only when that guard sum is non-negative. All current AMS2 files pass this
check. The parser's strict mode reports a failed check rather than silently
drawing incomplete geometry.

## Java implementation traced

The relevant path in `Telemetry.jar` is the obfuscated `zE.a(String)` binary
reader. It reads the 80-byte header, uses `Ae` for the Heap-permutation table and
little-endian float reconstruction, creates `zI` points in `XZY` mode, and adds
them to `zK`. The `zI` constructor maps the four decoded floats as distance, X,
Z, Y and unpacks DRS/sector from the final byte. `zE` skips global record zero.

## Parser usage

Summarize one file:

```powershell
py -3 .\tb_parser.py .\tracks_a2\barcelona\barcelona_boundaries.tb
```

Convert one file to CSV or JSON:

```powershell
py -3 .\tb_parser.py .\tracks_a2\barcelona\barcelona_boundaries.tb --format csv -o .\barcelona_boundaries.csv
py -3 .\tb_parser.py .\tracks_a2\barcelona\barcelona_boundaries.tb --format json -o .\barcelona_boundaries.json
```

Recursively convert every `.tb`, preserving its relative folder structure:

```powershell
py -3 .\tb_parser.py .\tracks_a2 --format csv -o .\parsed_tb
```

CSV and JSON use semantic coordinate names (`x`, `y`, `z`). The on-disk float
order is distance, X, Z, Y. The sentinel is reported as metadata in JSON and is
excluded from normal CSV rows; pass `--include-sentinel` to include it in CSV.

## Current AMS2 corpus observations

Across the 122 decrypted `.tb` files in `tracks_a2`:

- every payload has an exact 20-byte record stride
- every mode field is `1`
- 23 of the 24 possible float selectors occur
- decoded display names are 10 to 30 UTF-8 bytes
- usable point counts range from 0 to 21,881
- sector values are 0, 1, or 2
- no DRS or reserved-flag points are present
- no guard checks fail and no decoded floats are non-finite

