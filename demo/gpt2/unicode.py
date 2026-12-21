#!/usr/bin/env python3
"""Generate src/tokenizer/unicode.mach, the character tables of the tokenizers.

For byte-level BPE the classes are \\p{L}, \\p{N} and \\s as the Hugging Face
tokenizers library evaluates them. Its tables follow the Unicode version named
below, so this script refuses to run on a Python whose unicodedata carries
another one.

For WordPiece the tables are what BERT's normalizer and pre-tokenizer do to
each character. The library's own tables for those are older than its regex
classes, so they are read from the library itself, one character at a time,
and the script refuses to run against another version of it.
"""

import pathlib
import sys
import unicodedata

import tokenizers
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

UNICODE = "16.0.0"
TOKENIZERS = "0.23.3"
SURROGATES = range(0xD800, 0xE000)
HANGUL = range(0xAC00, 0xD7A4)
LIMIT = 0x110000
PER_LINE = 4
OUTPUT = pathlib.Path(__file__).resolve().parents[2] / "src" / "tokenizer" / "unicode.mach"

# White_Space in PropList.txt is every separator plus these control characters
SPACE_CONTROLS = {0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85}
SEPARATORS = {"Zs", "Zl", "Zp"}

TEMPLATE = """\
# unicode character tables for pre-tokenization. generated from unicode {version} and tokenizers {library} by demo/gpt2/unicode.py, so change the generator and not this file

use std.types.size.usize;

val PAIR: usize = 2;
val QUAD: usize = 4;

# the most codepoints one character folds to
pub val FOLD_LIMIT: usize = 3;

# Hangul syllables decompose by arithmetic: a leading consonant, a vowel and an optional trailing consonant
val SYLLABLE_FIRST: u32 = 0xac00;
val SYLLABLE_COUNT: u32 = 11172;
val LEADING_FIRST:  u32 = 0x1100;
val VOWEL_FIRST:    u32 = 0x1161;
val TRAILING_BASE:  u32 = 0x11a7;
val VOWEL_COUNT:    u32 = 21;
val TRAILING_COUNT: u32 = 28;

val LETTERS: [_]u32 = [_]u32{{
{letters}
}};

val NUMBERS: [_]u32 = [_]u32{{
{numbers}
}};

val SPACES: [_]u32 = [_]u32{{
{spaces}
}};

# characters BERT's normalizer deletes: controls, format characters and private use
val CONTROLS: [_]u32 = [_]u32{{
{controls}
}};

# characters BERT's pre-tokenizer cuts off as a word of their own
val PUNCTUATION: [_]u32 = [_]u32{{
{punctuation}
}};

# characters BERT's normalizer sets apart as words of their own
val IDEOGRAPHS: [_]u32 = [_]u32{{
{ideographs}
}};

# characters uncased folding deletes: the accents left once a character is decomposed
val DROPPED: [_]u32 = [_]u32{{
{dropped}
}};

# a character and the one character it folds to, sorted by the first
val FOLDS: [_]u32 = [_]u32{{
{folds}
}};

# a character and the two or three it folds to, zero filling a missing third, sorted by the first
val SPLITS: [_]u32 = [_]u32{{
{splits}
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

# whether BERT's normalizer deletes a codepoint: a control other than tab, line feed and carriage return, a format
# character, a private use character, zero or the replacement character
# ---
# cp:  unicode scalar value
# ret: one for a deleted character
pub fun control(cp: u32) u1 {{
    ret within(?CONTROLS[0], $length_of(CONTROLS) / PAIR, cp);
}}

# whether BERT's pre-tokenizer makes a codepoint a word of its own: ASCII punctuation and symbols, and the
# punctuation categories
# ---
# cp:  unicode scalar value
# ret: one for punctuation
pub fun punctuation(cp: u32) u1 {{
    ret within(?PUNCTUATION[0], $length_of(PUNCTUATION) / PAIR, cp);
}}

# whether BERT's normalizer sets a codepoint apart as a word of its own: the CJK ideograph blocks
# ---
# cp:  unicode scalar value
# ret: one for an ideograph
pub fun ideograph(cp: u32) u1 {{
    ret within(?IDEOGRAPHS[0], $length_of(IDEOGRAPHS) / PAIR, cp);
}}

# the row of a table of width-wide rows sorted by their first cell that starts with cp, or count for none
fun row(table: *u32, count: usize, width: usize, cp: u32) usize {{
    var low:  usize = 0;
    var high: usize = count;
    for (low < high) {{
        val mid: usize = low + (high - low) / 2;
        if (cp < table[mid * width]) {{ high = mid; }}
        or (cp > table[mid * width]) {{ low = mid + 1; }}
        or                           {{ ret mid; }}
    }}
    ret count;
}}

# what an uncased BERT normalizer makes of one codepoint: decomposed, its accents dropped, then lowercased
# ---
# cp:  unicode scalar value
# out: receives the codepoints it becomes
# ret: how many, zero for a character that is dropped
pub fun fold(cp: u32, out: *[FOLD_LIMIT]u32) usize {{
    if (within(?DROPPED[0], $length_of(DROPPED) / PAIR, cp)) {{ ret 0; }}

    if (cp >= SYLLABLE_FIRST && cp - SYLLABLE_FIRST < SYLLABLE_COUNT) {{
        val index: u32 = cp - SYLLABLE_FIRST;
        out[0][0] = LEADING_FIRST + index / (VOWEL_COUNT * TRAILING_COUNT);
        out[0][1] = VOWEL_FIRST + index % (VOWEL_COUNT * TRAILING_COUNT) / TRAILING_COUNT;
        out[0][2] = TRAILING_BASE + index % TRAILING_COUNT;
        if (index % TRAILING_COUNT == 0) {{ ret 2; }}
        ret 3;
    }}

    val singles: usize = $length_of(FOLDS) / PAIR;
    val one:     usize = row(?FOLDS[0], singles, PAIR, cp);
    if (one != singles) {{
        out[0][0] = FOLDS[one * PAIR + 1];
        ret 1;
    }}

    val several: usize = $length_of(SPLITS) / QUAD;
    val many:    usize = row(?SPLITS[0], several, QUAD, cp);
    if (many != several) {{
        out[0][0] = SPLITS[many * QUAD + 1];
        out[0][1] = SPLITS[many * QUAD + 2];
        out[0][2] = SPLITS[many * QUAD + 3];
        if (out[0][2] == 0) {{ ret 2; }}
        ret 3;
    }}

    out[0][0] = cp;
    ret 1;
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

test bert_classes {{
    if (!control(0) || !control(0x7f) || !control(0xad) || !control(0x200b) || !control(0xfffd) || !control(0xe000)) {{ ret 1; }}
    if (control(0x09) || control(0x0a) || control(0x0d) || control(' ') || control('a') || control(0x378))           {{ ret 2; }}
    if (!punctuation('!') || !punctuation('$') || !punctuation('~') || !punctuation(0x2014) || !punctuation(0x3002)) {{ ret 3; }}
    if (punctuation('a') || punctuation('7') || punctuation(' ') || punctuation(0x20ac))                             {{ ret 4; }}
    if (!ideograph(0x4e2d) || !ideograph(0x3400) || !ideograph(0x20000) || ideograph(0x3042) || ideograph(0xac00))   {{ ret 5; }}
}}

test folds {{
    var out: [FOLD_LIMIT]u32;
    if (fold('A', ?out) != 1 || out[0] != 'a' || fold('a', ?out) != 1 || out[0] != 'a')           {{ ret 1; }}
    if (fold(0xc9, ?out) != 1 || out[0] != 'e' || fold(0x130, ?out) != 1 || out[0] != 'i')        {{ ret 2; }}
    if (fold(0x3a9, ?out) != 1 || out[0] != 0x3c9 || fold(0x304c, ?out) != 1 || out[0] != 0x304b) {{ ret 3; }}
    if (fold(0x301, ?out) != 0 || fold(0x4e2d, ?out) != 1 || out[0] != 0x4e2d)                    {{ ret 4; }}
    if (fold(0x9cb, ?out) != 2 || out[0] != 0x9c7 || out[1] != 0x9be)                             {{ ret 5; }}

    # a syllable with a trailing consonant and one without
    if (fold(0xac01, ?out) != 3 || out[0] != 0x1100 || out[1] != 0x1161 || out[2] != 0x11a8) {{ ret 6; }}
    if (fold(0xac00, ?out) != 2 || out[0] != 0x1100 || out[1] != 0x1161)                     {{ ret 7; }}
    if (fold(0xd7a3, ?out) != 3 || out[0] != 0x1112 || out[1] != 0x1175 || out[2] != 0x11c2) {{ ret 8; }}
}}
"""


def scalars():
    return (cp for cp in range(LIMIT) if cp not in SURROGATES)


def members(member):
    found = []
    for cp in scalars():
        if not member(cp):
            continue
        if found and found[-1][1] == cp - 1:
            found[-1][1] = cp
        else:
            found.append([cp, cp])
    return found


def cells(values, width):
    """Rows of hexadecimal cells, width values to a table row and PER_LINE table rows to a line."""
    rows = [" ".join(f"0x{v:06x}," for v in values[i:i + width]) for i in range(0, len(values), width)]
    lines = [" ".join(rows[i:i + PER_LINE * 2 // width]) for i in range(0, len(rows), PER_LINE * 2 // width)]
    return "\n".join("    " + line for line in lines)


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

    if tokenizers.__version__ != TOKENIZERS:
        sys.exit(f"tokenizers is {tokenizers.__version__}, the tables need {TOKENIZERS}")

    # what the library does to each character alone, which is what it does to it in any text
    clean = BertNormalizer(clean_text=True, handle_chinese_chars=False, strip_accents=False, lowercase=False)
    apart = BertNormalizer(clean_text=False, handle_chinese_chars=True, strip_accents=False, lowercase=False)
    uncased = BertNormalizer(clean_text=False, handle_chinese_chars=False, strip_accents=True, lowercase=True)
    words = BertPreTokenizer()

    controls = members(lambda cp: clean.normalize_str(chr(cp)) == "")
    punctuation = members(lambda cp: len(words.pre_tokenize_str("a" + chr(cp) + "a")) == 3)
    ideographs = members(lambda cp: apart.normalize_str(chr(cp)) != chr(cp))
    folded = {cp: uncased.normalize_str(chr(cp)) for cp in scalars() if cp not in HANGUL}
    dropped = members(lambda cp: folded.get(cp) == "")
    folds = [v for cp, to in sorted(folded.items()) if len(to) == 1 and to != chr(cp) for v in (cp, ord(to))]
    splits = [v for cp, to in sorted(folded.items()) if len(to) > 1 for v in [cp] + [ord(c) for c in to] + [0] * (3 - len(to))]
    if any(len(to) > 3 for to in folded.values()):
        sys.exit("a character folds to more than three")

    # the syllables are left to arithmetic, which must be what the library does
    for cp in HANGUL:
        index = cp - HANGUL.start
        want = [0x1100 + index // 588, 0x1161 + index % 588 // 28] + ([0x11A7 + index % 28] if index % 28 else [])
        if [ord(c) for c in uncased.normalize_str(chr(cp))] != want:
            sys.exit(f"syllable {cp:#x} does not decompose by arithmetic")

    letters = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("L"))
    numbers = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("N"))
    spaces = ranges(lambda cp: cp in SPACE_CONTROLS or unicodedata.category(chr(cp)) in SEPARATORS)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(TEMPLATE.format(
        version=UNICODE,
        library=TOKENIZERS,
        controls=table(controls),
        punctuation=table(punctuation),
        ideographs=table(ideographs),
        dropped=table(dropped),
        folds=cells(folds, 2),
        splits=cells(splits, 4),
        letters=table(letters),
        numbers=table(numbers),
        spaces=table(spaces),
    ))
    print(f"{OUTPUT}: {len(letters)} letter, {len(numbers)} number and {len(spaces)} space ranges, "
          f"{len(controls)} control, {len(punctuation)} punctuation and {len(dropped)} dropped ranges, "
          f"{len(folds) // 2} folds and {len(splits) // 4} splits")


if __name__ == "__main__":
    main()
