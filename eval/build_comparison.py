"""Build the model comparison table from the saved benchmark and RAGAS files.

Reads, for each profile P (by default `local` and `local_alt`):
- eval/results/P.csv and P.csv.meta.json (eval/run_benchmark.py),
- eval/results/ragas_P.csv.meta.json (rag/ragas_eval.py --from-benchmark).

Nothing is run again except the saved SQL of the `figure` questions, which is
re-executed read-only to score it (the benchmark kept the SQL, not the rows):

- SQL accuracy (n = 15 `figure` questions): the saved `sql` goes through the
  agent's own path, `validate_sql` + `run_sql` (DuckDB read-only, no external
  access), and the rows are scored with `is_correct` from eval/compare_sql.py,
  unchanged (1% relative tolerance, no unit or scale normalization). A
  question without SQL (wrong route or error), or whose tool call ended with
  an error, counts as wrong. This measures the generated SQL, not the wording
  of the final answer, which is not checked automatically.
- Routing accuracy (n = 40): rows with `wrong_route` = 0, overall and per
  question type (`text` 25, `figure` 15).
- Latency: mean, median and p95 (linear interpolation) of `time_s`.
- Tokens per question: mean of `input_tokens` and `output_tokens`.
- Cost per question: mean of `cost_usd` (0 for local models: `free: true`).
- Tool errors: sums of `bad_args`, `bad_sql` (failed SQL attempts) and
  `wrong_route`, and the number of rows whose `error` is not empty.
- RAGAS: per metric, the mean over the scored rows (with n) and the mean over
  all 25 text rows counting unscorable or unscored rows as 0.

Outputs:
- the Markdown table on stdout, or written between the markers
  `<!-- comparison-table:start -->` and `<!-- comparison-table:end -->` of
  `--doc` (the rest of the document is not touched);
- eval/results/model_comparison_sql.csv: per profile and question, the saved
  SQL, the re-executed rows and whether they are correct.

Usage:
    poetry run python eval/build_comparison.py
    poetry run python eval/build_comparison.py --doc docs/model_comparison.md
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / 'eval' / 'results'
SQL_OUTPUT = RESULTS_DIR / 'model_comparison_sql.csv'
START, END = '<!-- comparison-table:start -->', '<!-- comparison-table:end -->'

sys.path.insert(0, str(ROOT / 'eval'))
from compare_sql import DB_PATH, SQL_PATH, expected_answers, format_expected, is_correct  # noqa: E402
from run_benchmark import percentile  # noqa: E402


# =============================================================================
def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def rerun_sql(sql: str) -> dict:
    """Run a saved SQL the way the agent's tool does: validate, then read-only DuckDB."""
    from financial_analyst_agent.sql.tool import run_sql
    from financial_analyst_agent.sql.validator import InvalidSQLError, UnsafeSQLError, validate_sql

    try:
        return run_sql(validate_sql(sql))
    except (UnsafeSQLError, InvalidSQLError) as exc:
        return {'sql': sql, 'rows': [], 'error': f'{type(exc).__name__}: {exc}'}


def sql_accuracy(
    rows: list[dict], expected: dict[str, dict], rerun=rerun_sql
) -> tuple[int, int, list[dict]]:
    """(correct, total, per-question detail) over the `figure` rows."""
    detail = []
    for row in rows:
        if row['type'] != 'figure':
            continue
        if not row['sql']:
            result, reason = {'rows': [], 'error': 'no SQL'}, 'no SQL (route or error)'
        elif 'query_sql' in row['error']:
            # The tool ended with an error: the saved SQL is the last failed attempt.
            result, reason = {'rows': [], 'error': 'tool error'}, 'tool error in the run'
        else:
            result = rerun(row['sql'])
            reason = result['error'] or ''
        ok = is_correct(result, expected[row['id']])
        detail.append(
            {
                'profile': row['profile'],
                'model': row['model'],
                'id': row['id'],
                'route': row['route'],
                'expected_values': format_expected(expected[row['id']]),
                'rows': json.dumps(result['rows'], default=str),
                'correct': 'yes' if ok else 'no',
                'reason': reason,
                'sql': row['sql'],
            }
        )
    return sum(d['correct'] == 'yes' for d in detail), len(detail), detail


def routing(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """Correct routes overall and per question type (only rows with `expected_route`)."""
    out = {}
    for label in ('all', 'text', 'figure'):
        routed = [r for r in rows if r['wrong_route'] != '' and label in ('all', r['type'])]
        out[label] = (sum(r['wrong_route'] == '0' for r in routed), len(routed))
    return out


def model_row(
    profile: str, expected: dict, results_dir: Path = RESULTS_DIR
) -> tuple[dict, list[dict]]:
    """Every figure of one table row, and the per-question SQL detail."""
    rows = read_csv(results_dir / f'{profile}.csv')
    meta = read_json(results_dir / f'{profile}.csv.meta.json')
    ragas_meta = read_json(results_dir / f'ragas_{profile}.csv.meta.json')
    times = [float(r['time_s']) for r in rows]
    correct, total, detail = sql_accuracy(rows, expected)
    n = len(rows)
    return {
        'profile': profile,
        'model': meta['model'],
        'commit': meta['commit'][:7],
        'date': meta['started_at'][:10],
        'n': n,
        'ragas': ragas_meta['summary'],
        'judge': ragas_meta['judge_model'],
        'ragas_version': ragas_meta['ragas_version'],
        'sql': (correct, total),
        'routing': routing(rows),
        'latency': (statistics.mean(times), statistics.median(times), percentile(times, 0.95)),
        'tokens': (
            sum(int(r['input_tokens']) for r in rows) / n,
            sum(int(r['output_tokens']) for r in rows) / n,
        ),
        'tokens_incomplete': sum(r['tokens_incomplete'] == 'True' for r in rows),
        'cost': sum(float(r['cost_usd']) for r in rows) / n,
        'bad_args': sum(int(r['bad_args']) for r in rows),
        'bad_sql': sum(int(r['bad_sql']) for r in rows),
        'sql_attempts': sum(int(r['sql_attempts']) for r in rows),
        'wrong_route': sum(int(r['wrong_route']) for r in rows if r['wrong_route'] != ''),
        'error_rows': sum(bool(r['error']) for r in rows),
    }, detail


# =============================================================================
def pct(a: int, b: int) -> str:
    return f'{a}/{b} ({100 * a / b:.1f}%)'


def ragas_cell(summary: dict, metric: str) -> str:
    s = summary[metric]
    scored = 'n/a' if s['mean_scored'] is None else f'{s["mean_scored"]:.3f}'
    return f'{scored} (n={s["n_scored"]}) / {s["mean_unscorable_as_zero"]:.3f}'


def table(models: list[dict]) -> str:
    head = [
        'Model (profile)',
        'Faithfulness: scored (n) / unscorable as 0',
        'Answer relevancy: scored (n) / unscorable as 0',
        'SQL accuracy (n=15)',
        'Routing (n=40)',
        'Routing text / figure',
        'Latency s: mean / median / p95',
        'Tokens per question: in / out',
        'Cost per question (USD)',
        'bad_args / bad_sql (of attempts) / wrong_route / error rows',
    ]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for m in models:
        r = m['routing']
        cells = [
            f'`{m["model"]}` (`{m["profile"]}`)',
            ragas_cell(m['ragas'], 'faithfulness'),
            ragas_cell(m['ragas'], 'answer_relevancy'),
            pct(*m['sql']),
            pct(*r['all']),
            f'{r["text"][0]}/{r["text"][1]} / {r["figure"][0]}/{r["figure"][1]}',
            ' / '.join(f'{v:.1f}' for v in m['latency']),
            f'{m["tokens"][0]:.0f} / {m["tokens"][1]:.0f}',
            f'{m["cost"]:.2f} (local)',
            f'{m["bad_args"]} / {m["bad_sql"]} (of {m["sql_attempts"]}) / {m["wrong_route"]} / {m["error_rows"]}',
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append('')
    for m in models:
        incomplete = (
            f', {m["tokens_incomplete"]} rows with incomplete tokens'
            if m['tokens_incomplete']
            else ''
        )
        lines.append(
            f'- `{m["profile"]}`: `{m["model"]}`, run on {m["date"]}, commit `{m["commit"]}`, '
            f'{m["n"]} questions{incomplete}; RAGAS judge `{m["judge"]}` (ragas {m["ragas_version"]}).'
        )
    return '\n'.join(lines)


def write_doc(path: Path, block: str) -> None:
    text = path.read_text(encoding='utf-8')
    if START not in text or END not in text:
        raise SystemExit(f'{path} needs the markers {START} and {END}')
    before, rest = text.split(START, 1)
    after = rest.split(END, 1)[1]
    path.write_text(f'{before}{START}\n{block}\n{END}{after}', encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--profiles', default='local,local_alt', help='comma-separated profiles')
    parser.add_argument('--doc', type=Path, help='write the table between the markers of this file')
    args = parser.parse_args(argv)

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        expected = expected_answers(con, SQL_PATH)
    models, details = [], []
    for profile in args.profiles.split(','):
        model, detail = model_row(profile, expected)
        models.append(model)
        details.extend(detail)

    with SQL_OUTPUT.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)

    block = table(models)
    if args.doc:
        write_doc(args.doc, block)
        print(f'Table written to {args.doc}; SQL detail in {SQL_OUTPUT.relative_to(ROOT)}')
    else:
        print(block)
    return 0


if __name__ == '__main__':
    sys.exit(main())
