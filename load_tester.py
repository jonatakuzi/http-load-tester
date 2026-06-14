"""
load_tester.py — Concurrent HTTP Load Tester
Fires N parallel HTTP requests at a URL and reports latency, throughput, and errors.

Usage:
    python load_tester.py run <url>
    python load_tester.py run <url> --requests 200 --concurrency 20
    python load_tester.py run <url> --method POST --body '{"key":"val"}' --header "Content-Type:application/json"
    python load_tester.py run <url> --timeout 5 --export results.csv

All checks use Python's standard library only (urllib, threading, statistics, argparse).
"""

import argparse
import concurrent.futures
import csv
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


# ── data types ────────────────────────────────────────────────────────────────

@dataclass
class RequestResult:
    status:     int
    latency_ms: float
    error:      Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and 200 <= self.status < 400


@dataclass
class Report:
    url:          str
    n_requests:   int
    concurrency:  int
    method:       str
    total_time_s: float
    results:      List[RequestResult]

    @property
    def successes(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def errors(self) -> int:
        return len(self.results) - self.successes

    @property
    def throughput(self) -> float:
        return self.n_requests / self.total_time_s if self.total_time_s else 0

    @property
    def latencies(self) -> List[float]:
        return sorted(r.latency_ms for r in self.results if r.error is None)

    @property
    def status_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for r in self.results:
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts


# ── core logic ────────────────────────────────────────────────────────────────

def _pct(data: List[float], p: float) -> float:
    """Return the p-th percentile of a sorted list."""
    if not data:
        return 0.0
    idx = max(0, min(int(len(data) * p / 100), len(data) - 1))
    return data[idx]


def _do_request(
    url:     str,
    method:  str,
    headers: Dict[str, str],
    body:    Optional[bytes],
    timeout: float,
) -> RequestResult:
    """Send a single HTTP request and return timing + status."""
    req = urllib.request.Request(url, method=method, headers=headers)
    if body:
        req.data = body

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000
        return RequestResult(status=0, latency_ms=ms, error=str(exc))

    ms = (time.perf_counter() - t0) * 1000
    return RequestResult(status=status, latency_ms=ms)


def run_test(
    url:         str,
    n_requests:  int  = 100,
    concurrency: int  = 10,
    method:      str  = "GET",
    headers:     Optional[Dict[str, str]] = None,
    body:        Optional[bytes] = None,
    timeout:     float = 10.0,
) -> Report:
    """
    Fire n_requests HTTP requests with up to concurrency in-flight at once.
    Returns a Report with full per-request results.
    """
    if headers is None:
        headers = {}

    results: List[RequestResult] = []
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(_do_request, url, method, headers, body, timeout)
            for _ in range(n_requests)
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    total = time.perf_counter() - t0
    return Report(
        url=url,
        n_requests=n_requests,
        concurrency=concurrency,
        method=method,
        total_time_s=total,
        results=results,
      )


# ── output ────────────────────────────────────────────────────────────────────

_HR = "─" * 60


def print_report(report: Report) -> None:
    """Print a human-readable load test report to stdout."""
    lats = report.latencies

    print(f"\n{'Load Test Report':^60}")
    print("=" * 60)
    print(f"  URL          : {report.url}")
    print(f"  Method       : {report.method}")
    print(f"  Requests     : {report.n_requests}")
    print(f"  Concurrency  : {report.concurrency}")
    print(f"  Total time   : {report.total_time_s:.2f}s")
    print(f"  Throughput   : {report.throughput:.1f} req/s")
    print(_HR)
    print(f"  Succeeded    : {report.successes}")
    print(f"  Failed       : {report.errors}")
    print(_HR)

    if lats:
        print(f"  Latency (ms) :")
        print(f"    Min   : {min(lats):>8.1f}")
        print(f"    p50   : {_pct(lats, 50):>8.1f}")
        print(f"    p75   : {_pct(lats, 75):>8.1f}")
        print(f"    p95   : {_pct(lats, 95):>8.1f}")
        print(f"    p99   : {_pct(lats, 99):>8.1f}")
        print(f"    Max   : {max(lats):>8.1f}")
        print(f"    Mean  : {statistics.mean(lats):>8.1f}")
        print(f"    StdDev: {statistics.pstdev(lats):>8.1f}")
        print(_HR)

    print("  Status codes :")
    for code, count in sorted(report.status_counts.items()):
        label = "OK" if 200 <= code < 400 else "ERR" if code else "NET"
        bar   = "█" * min(count, 40)
        print(f"    {code or 'net-err':>7}  {count:>5}  {bar}")

    err_samples = [r for r in report.results if r.error]
    if err_samples:
        print(_HR)
        print("  Sample errors (first 5):")
        for r in err_samples[:5]:
            print(f"    {r.error}")

    print()


def export_csv(report: Report, path: str) -> None:
    """Write per-request results to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["request_num", "status", "latency_ms", "success", "error"])
        for i, r in enumerate(report.results, start=1):
            w.writerow([i, r.status, f"{r.latency_ms:.2f}",
                        "true" if r.success else "false",
                        r.error or ""])
    print(f"✓ Results exported to {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_headers(raw: List[str]) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    for h in raw or []:
        if ":" not in h:
            sys.exit(f"Invalid header (expected 'Key:Value'): {h!r}")
        k, v = h.split(":", 1)
        headers[k.strip()] = v.strip()
    return headers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="load_tester.py",
        description="Concurrent HTTP load tester — latency, throughput, and error analysis",
    )
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a load test against a URL")
    run.add_argument("url",                 help="Target URL (include http:// or https://)")
    run.add_argument("-n", "--requests",    type=int, default=100,
                     help="Total number of requests (default: 100)")
    run.add_argument("-c", "--concurrency", type=int, default=10,
                     help="Number of concurrent workers (default: 10)")
    run.add_argument("-m", "--method",      default="GET",
                     help="HTTP method (default: GET)")
    run.add_argument("-b", "--body",        default=None,
                     help="Request body string (for POST/PUT)")
    run.add_argument("-H", "--header",      dest="headers", action="append",
                     metavar="Key:Value",
                     help="Add a request header (repeatable)")
    run.add_argument("-t", "--timeout",     type=float, default=10.0,
                     help="Per-request timeout in seconds (default: 10)")
    run.add_argument("--export",            metavar="FILE",
                     help="Export per-request results to a CSV file")

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "run":
        headers = _parse_headers(args.headers)
        body    = args.body.encode() if args.body else None

        print(f"Starting load test → {args.url}")
        print(f"  {args.requests} requests  |  concurrency {args.concurrency}  |  {args.method}")

        report = run_test(
            url=args.url,
            n_requests=args.requests,
            concurrency=args.concurrency,
            method=args.method,
            headers=headers,
            body=body,
            timeout=args.timeout,
        )

        print_report(report)

        if args.export:
            export_csv(report, args.export)

        if report.errors > report.n_requests // 2:
            sys.exit(1)


if __name__ == "__main__":
    main()
