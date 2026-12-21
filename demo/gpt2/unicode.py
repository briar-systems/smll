#!/usr/bin/env python3
"""Generate src/tokenizer/unicode.mach, the character classes of GPT-2's pre-tokenizer.

The classes are \\p{L}, \\p{N} and \\s as the Hugging Face tokenizers library
evaluates them. Its tables follow the Unicode version named below, so this
script refuses to run on a Python whose unicodedata carries another one.
"""

import pathlib
import sys
import unicodedata

UNICODE = "16.0.0"
LIMIT = 0x110000
PER_LINE = 4
OUTPUT = pathlib.Path(__file__).resolve().parents[2] / "src" / "tokenizer" / "unicode.mach"

# White_Space in PropList.txt is every separator plus these control characters
SPACE_CONTROLS = {0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85}
SEPARATORS = {"Zs", "Zl", "Zp"}

TEMPLATE = """\
# unicode character classes for byte-level pre-tokenization. generated from unicode {version} by demo/gpt2/unicode.py, so change the generator and not this file

use std.types.size.usize;

val PAIR: usize = 2;

val LETTERS: [_]u32 = [_]u32{{
{letters}
}};

val NUMBERS: [_]u32 = [_]u32{{
{numbers}
}};

val SPACES: [_]u32 = [_]u32{{
{spaces}
}};

# search sorted inclusive ranges stored as first and last pairs
fun within(ranges: *u32, count: usize, cp: u32) u1 {{
    var low:  usize = 0;
    var high: usize = count;
    for (low < high) {{
        val mid: usize = low + (high - low) / 2;
        if (cp < ranges[mid * PAIR])     {{ high = mid; }}
        or (cp > ranges[mid * PAIR + 1]) {{ low = mid + 1; }}
        or                               {{ ret 1; }}
    }}
    ret 0;
}}

# whether a codepoint is a letter, general category L
# ---
# cp:  unicode scalar value
# ret: one for a letter
pub fun letter(cp: u32) u1 {{
    ret within(?LETTERS[0], $length_of(LETTERS) / PAIR, cp);
}}

# whether a codepoint is a number, general category N
# ---
# cp:  unicode scalar value
# ret: one for a decimal digit, letter number or other number
pub fun number(cp: u32) u1 {{
    ret within(?NUMBERS[0], $length_of(NUMBERS) / PAIR, cp);
}}

# whether a codepoint has the White_Space property
# ---
# cp:  unicode scalar value
# ret: one for whitespace
pub fun space(cp: u32) u1 {{
    ret within(?SPACES[0], $length_of(SPACES) / PAIR, cp);
}}

test letter_scripts {{
    if (!letter('a') || !letter('Z') || !letter(0xe9) || !letter(0x4e2d) || !letter(0x3b1)) {{ ret 1; }}
    if (letter('0') || letter('_') || letter(' ') || letter(0x1f600) || letter(0x301))      {{ ret 2; }}
    if (!letter(0x20000) || letter(0x10ffff))                                               {{ ret 3; }}
}}

test number_kinds {{
    if (!number('7') || !number(0x663) || !number(0xbd) || !number(0x2167) || !number(0x3007)) {{ ret 1; }}
    if (number('a') || number('.') || number(0x4e2d) || number(0x3008))                        {{ ret 2; }}
}}

test space_property {{
    if (!space(' ') || !space(0x0a) || !space(0x09) || !space(0x85) || !space(0xa0) || !space(0x3000)) {{ ret 1; }}
    if (space('a') || space(0x1c) || space(0x1f) || space(0x200b) || space(0xfeff))                    {{ ret 2; }}
}}
"""


def ranges(member):
    found = []
    for cp in range(LIMIT):
        if not member(cp):
            continue
        if found and found[-1][1] == cp - 1:
            found[-1][1] = cp
        else:
            found.append([cp, cp])
    return found


def table(found):
    cells = [f"0x{first:06x}, 0x{last:06x}," for first, last in found]
    rows = [" ".join(cells[i:i + PER_LINE]) for i in range(0, len(cells), PER_LINE)]
    return "\n".join("    " + row for row in rows)


def main():
    if unicodedata.unidata_version != UNICODE:
        sys.exit(f"unicodedata is {unicodedata.unidata_version}, the tables need {UNICODE}")

    letters = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("L"))
    numbers = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("N"))
    spaces = ranges(lambda cp: cp in SPACE_CONTROLS or unicodedata.category(chr(cp)) in SEPARATORS)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(TEMPLATE.format(
        version=UNICODE,
        letters=table(letters),
        numbers=table(numbers),
        spaces=table(spaces),
    ))
    print(f"{OUTPUT}: {len(letters)} letter, {len(numbers)} number and {len(spaces)} space ranges")


if __name__ == "__main__":
    main()
