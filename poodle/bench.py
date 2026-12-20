"""Sequential local server comparison. Use a fresh output name for each experiment."""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import pathlib
import random
import re
import secrets
import statistics
import subprocess
import time

from cases import cases, grade

P = pathlib.Path
LAB = P(".lab")


def config(name):
    mode, *options = name.split("+")
    if not re.fullmatch(r"base|ng[1-9]\d*(?:(?:mtp|df)[1-9]\d*)?|(?:mtp|df)[1-9]\d*", mode):
        raise ValueError(name)
    args = []
    env = {}
    specs = []
    for group, num in re.findall(r"(ng|mtp|df)(\d+)", mode):
        if group == "ng":
            specs.append("ngram-simple")
            args += ["--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", num]
        else:
            specs.append("draft-mtp" if group == "mtp" else "draft-dflash")
            args += ["--spec-draft-n-max", num]
            if group == "df":
                args += ["--spec-draft-model", str(LAB / "dflash.gguf")]
    if specs:
        args += ["--spec-type", ",".join(specs)]
    if not specs and mode != "base":
        raise ValueError(mode)
    for opt in options:
        if opt == "bs":
            args += ["--backend-sampling"]
        elif opt.startswith("n") and opt[1:].isdigit():
            args[args.index("--spec-ngram-simple-size-n") + 1] = opt[1:]
        else:
            k, _, v = opt.partition("=")
            if k not in (
                "k",
                "trace",
                "verify",
                "greedy",
                "split",
                "static",
                "adapt",
                "scalar",
                "mma",
                "nt",
                "late",
                "top",
                "policy",
                "tree",
            ) or (v and not v.isdigit()):
                raise ValueError(opt)
            env["POODLE_" + k.upper()] = v or "1"
    return args, env


@contextlib.contextmanager
def server(name, log, port):
    args, extra = config(name)
    binary = os.getenv("ENGINE", "build-metal/bin/llama-server") if extra else ".lab/stock"
    args = [
        binary,
        "-m",
        os.environ["MODEL"],
        "-ngl",
        "99",
        "-fa",
        "on",
        "-np",
        "1",
        "-c",
        "4096",
        "--no-webui",
        "--jinja",
        "--reasoning",
        "off",
        "--cache-ram",
        "0",
        "--perf",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        *args,
    ]
    key = secrets.token_hex(16)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POODLE_", "LLAMA_ARG_"))}
    env.update(extra, LLAMA_API_KEY=key)
    with open(log, "w") as f:
        print(args, extra, file=f, flush=True)
        p = subprocess.Popen(args, env=env, stdout=f, stderr=f)

        def request(body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
            try:
                conn.request(
                    "POST" if body else "GET",
                    ("/v1/chat/completions" if "messages" in body else "/completion")
                    if body
                    else "/health",
                    json.dumps(body) if body else None,
                    {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                if body and body.get("stream") and resp.status == 200:
                    tokens, pieces = [], []
                    first = None
                    for raw in resp:
                        if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                            continue
                        event = json.loads(raw[6:])
                        if event.get("content") and first is None:
                            first = time.perf_counter()
                        pieces.append(event.get("content", ""))
                        tokens.extend(event.get("tokens", []))
                        if event.get("stop"):
                            if first is None:
                                raise RuntimeError("empty stream")
                            return dict(event, content="".join(pieces), tokens=tokens, first=first)
                    raise RuntimeError("stream ended before final timings")
                result = json.loads(resp.read())
                if resp.status != 200:
                    raise RuntimeError(result)
                return result
            finally:
                conn.close()

        try:
            for _ in range(600):
                if p.poll() is not None:
                    raise RuntimeError(f"server exited, see {log}")
                try:
                    request()
                    break
                except (OSError, RuntimeError):
                    time.sleep(0.2)
            else:
                raise RuntimeError("timeout")
            yield request, p.pid, binary
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def generate(request, prompt, n=96, stream=False):
    formatted = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    start = time.perf_counter()
    r = request(
        {
            "prompt": formatted,
            "n_predict": n,
            "cache_prompt": False,
            "temperature": 0,
            "seed": 42,
            "return_tokens": True,
            "stream": stream,
        }
    )
    wall = (time.perf_counter() - start) * 1000
    t = r["timings"]
    assert not t["cache_n"] and t["predicted_n"] > 1 and r["tokens"] and t["prompt_n"] > 1, r
    if stream:
        t["ttft_ms"] = (r["first"] - start) * 1000
    return dict(wall_ms=wall, **t, content=r["content"], tokens=r["tokens"], stop=r["stop_type"])


def quiet():
    # A separate Paws replay can start while a suite is in progress. Never
    # kill it. Wait, then discard and repeat any overlapping sample.
    while True:
        others = subprocess.run(
            ["pgrep", "-x", "llama-server|replay|stock"], capture_output=True, text=True, check=False
        )
        if others.returncode not in (0, 1):
            raise RuntimeError(others.stderr)
        yield {int(x) for x in others.stdout.split()}


# An open desktop application can keep a model resident even between calls.
# Detect activity from CPU time spent submitting work and handling requests.
_desktop = {}


def idle_desktop(pid):
    def info(number):
        result = subprocess.run(
            ["ps", "-p", str(number), "-o", "ppid=,time=,comm="],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return None
        parent, cpu, command = result.stdout.strip().split(maxsplit=2)
        return int(parent), sum(float(v) * 60**i for i, v in enumerate(reversed(cpu.split(":")))), command

    server_info = info(pid)
    if not server_info or not server_info[2].endswith("/llama-server"):
        return False
    parent = info(server_info[0])
    if not parent or not parent[2].endswith("/Paws.app/Contents/MacOS/Paws"):
        return False
    now = time.monotonic()
    cpu = server_info[1]
    previous, timestamp, last_busy = _desktop.get(pid, (cpu, now, now))
    if cpu - previous >= max(0.019, (now - timestamp) * 0.009):
        last_busy = now
    _desktop[pid] = (cpu, now, last_busy)
    return now - last_busy >= 3


def wait_idle(own=None):
    waited = False
    for running in quiet():
        if all(idle_desktop(pid) for pid in running - {own}):
            return waited
        if not waited:
            print("Pausing for other inference work", flush=True)
        waited = True
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--split", choices=["dev", "test", "original"], default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=727)
    ap.add_argument("--port", type=int, default=18539)
    ap.add_argument(
        "--block", type=int, default=0, help="restart and alternate server order every N requests"
    )
    ap.add_argument("--resume", action="store_true", help="resume a verified prefix of an interrupted run")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    original = args.split == "original"
    dataset = (
        [
            (k, v["request"], v["expected"])
            for k, v in json.loads(P(__file__).with_name("original.json").read_text()).items()
        ]
        if original
        else cases(args.split)
    )
    if args.limit:
        dataset = dataset[: args.limit]
    (LAB / "logs").mkdir(parents=True, exist_ok=True)
    path = LAB / (args.run + ".jsonl")
    existing = list(map(json.loads, path.read_text().splitlines())) if args.resume else []
    consumed = 0
    if args.resume and args.split == "test":
        lock = json.loads((LAB / (args.run + "-lock.json")).read_text())
        assert args.configs == [lock["baseline"], lock["candidate"]]
        assert (args.seed, args.rounds, args.block) == (lock["seed"], lock["repetitions"], lock["block"])
    with open(path, "a" if args.resume else "x") as out:
        for rnd in range(args.rounds):
            rng.shuffle(dataset)
            order = args.configs.copy()
            rng.shuffle(order)
            step = args.block or len(dataset)
            for offset in range(0, len(dataset), step):
                if offset:
                    order = order[1:] + order[:1]
                block = dataset[offset : offset + step]
                for name in order:
                    done = min(len(block), len(existing) - consumed)
                    if done:
                        engine = (
                            os.getenv("ENGINE", "build-metal/bin/llama-server")
                            if config(name)[1]
                            else ".lab/stock"
                        )
                        sha = hashlib.sha256(P(engine).read_bytes()).hexdigest()
                        for case, _, _ in block[:done]:
                            prev = existing[consumed]
                            assert (
                                prev["split"],
                                prev["config"],
                                prev["block"],
                                prev["rep"],
                                prev["case"],
                                prev["binary_sha256"],
                            ) == (args.split, name, offset, rnd, case, sha)
                            consumed += 1
                        if done == len(block):
                            continue
                    rates = []
                    print(time.strftime("%T"), name, rnd, flush=True)
                    log = LAB / "logs" / f"{args.run}-{rnd}-{offset}-{name}.log"
                    wait_idle()
                    if "AC Power" not in subprocess.check_output(["pmset", "-g", "batt"], text=True):
                        raise RuntimeError("Connect power to benchmark")
                    with server(name, log, args.port) as (request, pid, binary):
                        sha = hashlib.sha256(P(binary).read_bytes()).hexdigest()
                        for prompt in [
                            "List the first 20 elements in the periodic table.",
                            "Copy the following lines exactly.\n\nThe sky was dark as the last train left the station. We went home together.",
                        ]:
                            generate(request, prompt, 24)
                        for case, prompt, expected in block[done:]:
                            wait_idle(pid)
                            while True:
                                before = time.time()
                                monotonic = time.monotonic()
                                if original:
                                    start = time.perf_counter()
                                    reply = request(prompt)
                                    choice = reply["choices"][0]
                                    r = dict(
                                        wall_ms=(time.perf_counter() - start) * 1000,
                                        **reply["timings"],
                                        content=choice["message"]["content"],
                                        stop=choice["finish_reason"],
                                    )
                                    assert not r["cache_n"] and r["stop"] == "stop"
                                else:
                                    r = generate(request, prompt)
                                if abs(time.time() - before - (time.monotonic() - monotonic)) > 1:
                                    print(
                                        "System sleep interrupted a measurement. Repeating it.", flush=True
                                    )
                                    continue
                                if not wait_idle(pid):
                                    break
                            r.update(
                                block=offset,
                                resident_app_checked=bool(_desktop),
                                recorded=time.time(),
                                case=case,
                                split=args.split,
                                config=name,
                                rep=rnd,
                                passed=grade(case, r["content"], expected),
                                binary_sha256=sha,
                                rss_kib=int(
                                    subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="]).strip()
                                ),
                            )
                            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
                            rates.append(r["predicted_per_second"])
                        print(f"{statistics.geometric_mean(rates):.2f} t/s", flush=True)
    assert consumed == len(existing)


if __name__ == "__main__":
    main()
