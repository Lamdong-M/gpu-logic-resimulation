#!/usr/bin/env python3
"""Compare the backward SAIF subset used by ICCAD 2020 Problem C.

Compare ticks of T0, T1 and TX+TZ by tuple of instance names and net name.
Require matching timescale and duration. TC/IG and waveform order are out of
scope. Exit 0 on agreement, 1 on differences, 2 on invalid input.
"""
import json
import re
import sys
from pathlib import Path

TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[()]|(?:\\.|[^"()\s\\])+|\S')
EXAMPLES = 5


def ticks(value):
    # VCS writes e.g. 2972036001.00. Never round a fractional tick.
    if not re.fullmatch(r'[0-9]+(?:\.0+)?', value):
        raise ValueError(f'invalid tick count {value!r}')
    return int(value.split('.')[0])


def read_saif(path):
    text = Path(path).read_text(encoding='utf-8')
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    # cad20-tgls/Simulation/src/parser/SAIF.cpp omits this opening '('.
    text, repairs = re.subn(r'(?m)^[ \t]*DIVIDER[ \t]+/[ \t]*\)', '(DIVIDER /)', text, count=1)
    # Consume tokens lazily to avoid millions of short-lived strings in memory.
    tokens = (match.group() for match in TOKEN.finditer(text))
    signals = {}
    info = {'divider_repaired': bool(repairs)}
    instances = []

    def expect(want):
        token = next(tokens)
        if token != want:
            raise ValueError(f'expected {want!r}, found {token!r}')

    def nets():
        while (token := next(tokens)) != ')':
            if token != '(':
                raise ValueError(f'expected net, found {token!r}')
            name = (*instances, next(tokens))
            if name in signals:
                raise ValueError(f'duplicate signal {name}')
            values = {}
            while (token := next(tokens)) != ')':
                if token != '(':
                    raise ValueError(f'bad activity field for {name}')
                field = next(tokens)
                if field in values:
                    raise ValueError(f'duplicate {field} for {name}')
                values[field] = next(tokens)
                expect(')')
            if not {'T0', 'T1'} <= values.keys() or not {'TX', 'TZ'} & values.keys():
                raise ValueError(f'missing activity data for {name}')
            signals[name] = (ticks(values['T0']), ticks(values['T1']),
                             ticks(values.get('TX', '0')) + ticks(values.get('TZ', '0')))

    try:
        expect('(')
        expect('SAIFILE')
        while True:
            token = next(tokens)
            if token == ')':
                if instances:
                    instances.pop()
                    continue
                break
            if token != '(':
                raise ValueError(f'unexpected {token!r}')
            tag = next(tokens)
            if tag == 'INSTANCE':
                instances.append(next(tokens))
            elif tag in ('NET', 'PORT') and instances:
                nets()
            elif tag in ('TIMESCALE', 'DURATION') and not instances:
                if tag.lower() in info:
                    raise ValueError(f'duplicate {tag}')
                value = ticks(next(tokens))
                if tag == 'TIMESCALE':
                    unit = next(tokens)
                    if not value or unit not in ('s', 'ms', 'us', 'ns', 'ps', 'fs'):
                        raise ValueError(f'invalid timescale {value} {unit}')
                    info['timescale'] = f'{value} {unit}'
                else:
                    info['duration'] = value
                expect(')')
            elif not instances and tag in ('SAIFVERSION', 'DIRECTION', 'DESIGN', 'DATE',
                                          'VENDOR', 'PROGRAM_NAME', 'VERSION', 'DIVIDER'):
                while (token := next(tokens)) != ')':
                    if token == '(':
                        raise ValueError(f'unexpected nested field in {tag}')
            else:
                raise ValueError(f'unsupported section {tag}')
    except StopIteration:
        raise ValueError('truncated SAIF') from None

    if next(tokens, None) is not None:
        raise ValueError('trailing data after SAIFILE')
    if not signals or 'timescale' not in info or 'duration' not in info:
        raise ValueError('missing signals, timescale or duration')
    info['signals'] = len(signals)
    info['bad_duration_sums'] = sum(sum(v) != info['duration'] for v in signals.values())
    return info, signals


def compare(golden, actual):
    results = {}
    tables = []
    for key, path in [('golden', golden), ('actual', actual)]:
        try:
            results[key], data = read_saif(path)
        except (ValueError, OSError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
        tables.append(data)
    ref, out = tables
    missing, extra = ref.keys() - out.keys(), out.keys() - ref.keys()
    results.update(missing=len(missing), extra=len(extra), mismatches=0,
                   missing_examples=sorted(missing)[:EXAMPLES],
                   extra_examples=sorted(extra)[:EXAMPLES],
                   fields=['T0', 'T1', 'TX+TZ'], mismatch_examples=[])
    for name, value in ref.items():
        if name in out and value != out[name]:
            results['mismatches'] += 1
            if len(results['mismatch_examples']) < EXAMPLES:
                results['mismatch_examples'].append(
                    {'path': name, 'golden': value, 'actual': out[name]})
    results['matched'] = len(ref) - len(missing) - results['mismatches']
    results['metadata_match'] = all(results['golden'][k] == results['actual'][k]
                                    for k in ('timescale', 'duration'))
    results['ok'] = (results['metadata_match'] and not missing and not extra
                     and not results['mismatches'] and not results['golden']['bad_duration_sums']
                     and not results['actual']['bad_duration_sums'])
    return results


if __name__ == '__main__':
    try:
        if len(sys.argv) != 3:
            raise ValueError('usage: check_saif.py GOLDEN ACTUAL')
        result = compare(*sys.argv[1:])
    except ValueError as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}))
        sys.exit(2)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['ok'] else 1)
