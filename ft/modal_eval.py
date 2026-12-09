"""Score a model (or base + LoRA adapter) with Halo's ``eval_env.py`` on Modal: vLLM serves it from Halo's vLLM image on
one GPU behind a ``modal.forward`` tunnel, whose URL the server puts in an ephemeral ``modal.Dict`` for the eval, which
runs on CPU from the trainer image against it, once per seed; the client marks the Dict ``done`` to stop the server. The same entrypoint
samples RFT data (``--num-samples 8 --temperature 1.0 --save-trajectories``) and runs the data prep (``--prep``);
the ``sft`` entrypoint trains a Halo SFT config on one GPU and leaves the last checkpoint at ``/ft/runs/<tag>/final``.

    modal run ft/modal_eval.py::plumbing                     # CPU only: a fake /v1/models through the same tunnel path
    modal run ft/modal_eval.py::main --prep ft.hf_gsm8k.prep --prep-out /ft/data/hf_gsm8k
    modal run ft/modal_eval.py::main --model Qwen/Qwen3-1.7B --revision <sha> --dataset /ft/data/hf_gsm8k/eval/gsm8k_test.jsonl \\
        --tag base-gsm8k --gpu H100 --seeds 0 --temperature 0
    modal run ft/modal_eval.py::main --model /ft/runs/<run>/final --dataset ... --tag ft-gsm8k       # a full fine-tune
    modal run ft/modal_eval.py::sft --config ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml --tag hf-gsm8k-rft
    modal run ft/modal_eval.py::main --model <base> --adapter /ft/runs/<run>/adapter --dataset ...    # base + adapter

Results land on the ``halo-ft`` volume under ``/ft/runs/<tag>/``: per seed ``seed<s>.json`` (eval_env's per-example
dump) and, with --save-trajectories, ``seed<s>.trajectories.jsonl``; ``summary.json`` holds the scores. Env knobs read
at import: ``HALO_SRC`` (required: a Halo worktree nothing commits to during the run, since Modal uploads it) and ``FT_VLLM_IMAGE``.
"""

import json
import os
import pathlib
import secrets
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request

import modal

if modal.is_local() and not os.environ.get("HALO_SRC"):
    raise SystemExit("set HALO_SRC to a Halo worktree no one commits to during the run: Modal uploads it file by file")
HALO_SRC = pathlib.Path(os.environ.get("HALO_SRC", "/workspace"))
FT_DIR = pathlib.Path(__file__).resolve().parent
VLLM_IMAGE = os.environ.get("FT_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
# FT_TRAINER_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0 for a B200 run (FA4, e.g. gpt-oss with live sinks).
TRAINER_IMAGE = os.environ.get("FT_TRAINER_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
SERVED_NAME = "ftmodel"  # one name for base and trained model, so the eval command is identical for both
_IGNORE = [
    "**/__pycache__",
    "**/.pytest_cache",
    "**/.ruff_cache",
    ".git/**",
    "competition/results/**",
    "competition/trajectories.tar.gz",
    "checkpoints/**",
    "wandb/**",
]

ft_volume = modal.Volume.from_name("halo-ft", create_if_missing=True)
hf_volume = modal.Volume.from_name("halo-hf", create_if_missing=True)
VOLUMES = {"/ft": ft_volume, "/hf": hf_volume}
ENV = {"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"}

# The image's own python (PEP 668, no Modal runtime) keeps running vllm through its entry script; Modal's runtime runs
# on an added python, which gets the runtime's dependencies (typing_extensions, grpclib, ...) installed into its own
# site-packages, apart from vLLM's: without them the container fails at startup.
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .run_commands(
        f"/usr/local/bin/python -m pip install --no-cache-dir modal=={modal.__version__}",
        "/usr/local/bin/python -c 'import grpclib, typing_extensions, modal; print(\"modal runtime deps ok\")'",
    )
    .env(ENV)
)
client_image = (
    modal.Image.from_registry(TRAINER_IMAGE)
    .entrypoint([])
    .env({**ENV, "PYTHONPATH": "/workspace:/ftcode"})
    .add_local_dir(str(HALO_SRC), "/workspace", copy=False, ignore=_IGNORE)
    .add_local_dir(str(FT_DIR), "/ftcode/ft", copy=False, ignore=["**/__pycache__"])
)
app = modal.App("halo-ft")


def _vllm_cmd(
    model: str, revision: str, adapter: str, key: str, max_model_len: int, max_lora_rank: int, extra: str
) -> list[str]:
    cmd = ["vllm", "serve", model, "--port", "8000", "--host", "0.0.0.0", "--api-key", key]
    cmd += ["--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.90", "--seed", "0"]
    if revision:
        cmd += ["--revision", revision]
    if adapter:
        cmd += ["--served-model-name", "base", "--enable-lora", "--max-lora-rank", str(max_lora_rank)]
        cmd += ["--lora-modules", f"{SERVED_NAME}={adapter}"]
    else:
        cmd += ["--served-model-name", SERVED_NAME]
    return cmd + shlex.split(extra)


def _serve(cmd: list[str], rendezvous: modal.Dict, secret: str = "") -> None:
    """Run ``cmd`` (a server on port 8000), publish its tunnel URL as ``rendezvous["url"]`` and keep it up until the
    client puts ``done``; if the server exits first, put ``error`` and raise. ``started`` marks the function body
    reached, which a container failing at startup never does."""
    rendezvous.put("started", time.time())
    shown = shlex.join(cmd).replace(secret, "***") if secret else shlex.join(cmd)
    print("$ " + shown, flush=True)
    proc = subprocess.Popen(cmd)
    try:
        with modal.forward(8000) as tunnel:
            rendezvous.put("url", tunnel.url)
            print(f"tunnel {tunnel.url}", flush=True)
            while not rendezvous.contains("done"):
                if proc.poll() is not None:
                    rendezvous.put("error", f"server exited with code {proc.returncode} before the client finished")
                    raise RuntimeError(f"server exited with code {proc.returncode}")
                time.sleep(5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


@app.function(image=vllm_image, gpu="H100", volumes=VOLUMES, timeout=6 * 3600)
def serve_vllm(cmd: list[str], rendezvous: modal.Dict, key: str) -> None:
    _serve(cmd, rendezvous, secret=key)


_FAKE_MODELS = json.dumps({"object": "list", "data": [{"id": SERVED_NAME, "object": "model"}]})


@app.function(image=vllm_image, cpu=2.0, memory=8192, timeout=1800)
def serve_fake(rendezvous: modal.Dict) -> None:
    """The plumbing check's server, on the vLLM image without a GPU: reports ``vllm --version`` and the runtime's
    python, then ``python3 -m http.server`` answers /v1/models with the served name."""
    version = subprocess.run(["vllm", "--version"], capture_output=True, text=True, check=False)
    info = f"vllm --version: {(version.stdout or version.stderr).strip()[-200:]} (exit {version.returncode})"
    info += f"; runtime python {sys.executable}"
    print(info, flush=True)
    rendezvous.put("info", info)
    root = pathlib.Path("/tmp/fake")
    (root / "v1").mkdir(parents=True, exist_ok=True)
    (root / "v1" / "models").write_text(_FAKE_MODELS)
    _serve(["python3", "-m", "http.server", "8000", "--bind", "0.0.0.0", "--directory", str(root)], rendezvous)


def _wait_url(rendezvous: modal.Dict, timeout: float = 1800) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if rendezvous.contains("error"):
            raise RuntimeError(rendezvous.get("error"))
        if rendezvous.contains("url"):
            return rendezvous.get("url").rstrip("/")
        time.sleep(5)
    raise TimeoutError(f"no server URL after {timeout:.0f}s")


def _EVAL_TAKES_SEED() -> bool:  # noqa: N802 - the base tree's eval_env.py predates --seed (sampling then varies by order only)
    # The competition tip defines --seed in the shared eval_arguments.py, not in eval_env.py itself.
    srcs = ("scripts/environments/inference/eval_env.py", "scripts/environments/eval_arguments.py")
    return any((p := pathlib.Path("/workspace") / s).exists() and '"--seed"' in p.read_text() for s in srcs)


def _wait_ready(url: str, key: str, rendezvous: modal.Dict, timeout: float = 1800) -> None:
    deadline = time.time() + timeout
    last = ""
    while True:
        if rendezvous.contains("error"):
            raise RuntimeError(rendezvous.get("error"))
        try:
            req = urllib.request.Request(f"{url}/v1/models", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                served = [m["id"] for m in json.load(resp)["data"]]
            if SERVED_NAME in served:
                print(f"server ready: {served}", flush=True)
                return
            last = f"served {served}, no {SERVED_NAME}"
        except Exception as e:  # noqa: BLE001 - connection refused/502 until vLLM is up
            last = repr(e)
        if time.time() > deadline:
            raise TimeoutError(f"server at {url} not ready after {timeout:.0f}s: {last}")
        print(f"waiting for {url}/v1/models: {last}", flush=True)
        time.sleep(15)


def _score(path: pathlib.Path) -> dict:
    rows = json.loads(path.read_text())
    graded = [[s for s in r["samples"] if not s.get("generation_error")] for r in rows]
    graded = [g for g in graded if g]
    return {
        "n": len(rows),
        "graded": len(graded),
        "success@1": statistics.mean(float(g[0]["success"]) for g in graded) if graded else float("nan"),
        "mean_reward": statistics.mean(statistics.mean(s["reward"] for s in g) for g in graded)
        if graded
        else float("nan"),
        "errors": sum(1 for r in rows for s in r["samples"] if "error" in s or s.get("generation_error")),
    }


@app.function(image=client_image, volumes=VOLUMES, timeout=6 * 3600, cpu=8.0, memory=16384)
def run_eval(
    rendezvous: modal.Dict,
    key: str,
    tag: str,
    seeds: list[int],
    eval_args: list[str],
    save_trajectories: bool,
    post: str,
) -> dict:
    url = _wait_url(rendezvous)
    _wait_ready(url, key, rendezvous)
    out = pathlib.Path("/ft/runs") / tag
    out.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for seed in seeds:
        cmd = [
            "python",
            "scripts/environments/inference/eval_env.py",
            *eval_args,
            "--base_url",
            f"{url}/v1",
            "--model",
            SERVED_NAME,
            *(["--seed", str(seed)] if _EVAL_TAKES_SEED() else []),
            "--output_path",
            str(out / f"seed{seed}.json"),
        ]
        if save_trajectories:
            cmd += ["--save_trajectories", str(out / f"seed{seed}.trajectories.jsonl")]
        print("$ " + shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd="/workspace", env={**os.environ, "VLLM_API_KEY": key})
        per_seed[seed] = _score(out / f"seed{seed}.json")
        print(f"FTEVAL {tag} seed={seed} {json.dumps(per_seed[seed])}", flush=True)
    scores = [s["success@1"] for s in per_seed.values()]
    summary = {
        "tag": tag,
        "eval_args": eval_args,
        "per_seed": per_seed,
        "mean": statistics.mean(scores),
        "stdev": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        # False on a tree whose eval_env.py takes no --seed: the "seeds" are then independent, unreproducible runs
        # (vLLM's engine seed is fixed, but a request's draws depend on batch order); at temperature 0 they agree.
        "client_seed": _EVAL_TAKES_SEED(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if post:
        print("$ " + post, flush=True)
        done = subprocess.run(["bash", "-lc", post], check=True, cwd="/workspace", capture_output=True, text=True)
        print(done.stdout, done.stderr, flush=True)
        summary["post_output"] = (done.stdout + done.stderr)[-4000:]
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ft_volume.commit()
    return summary


@app.function(image=client_image, cpu=1.0, timeout=1800)
def probe(rendezvous: modal.Dict) -> tuple[str, str]:
    """The plumbing check's client: from the eval's image, read the URL and wait for /v1/models as run_eval does."""
    url = _wait_url(rendezvous, timeout=1200)
    _wait_ready(url, "plumbing", rendezvous, timeout=600)
    return url, rendezvous.get("info", "")


_STARTUP_LIMIT = 1200  # seconds for the server function to reach its body: an image pull, not a model load


def _with_server(spawn_server, spawn_client) -> object:
    """Spawn the server with a fresh rendezvous Dict and the client beside it, and return the client's result. Stops
    at once if the server function fails or returns first, or has not started (a container failing at startup is
    retried, never reaching the body) within _STARTUP_LIMIT; then cancels the client. The server is always stopped."""
    pending = (TimeoutError, modal.exception.TimeoutError)
    with modal.Dict.ephemeral() as rendezvous:
        start = time.time()
        server = spawn_server(rendezvous)
        client = spawn_client(rendezvous)
        finished = False
        try:
            while True:
                try:
                    result = client.get(timeout=10)
                    finished = True
                    return result
                except pending:
                    pass
                try:
                    server.get(timeout=0)
                except pending:
                    pass
                else:
                    raise RuntimeError("the server function returned before the client finished")
                if not rendezvous.contains("started") and time.time() - start > _STARTUP_LIMIT:
                    raise TimeoutError(
                        f"the server function did not start within {_STARTUP_LIMIT}s: its container is failing at "
                        "startup or still pulling; see the server's lines above"
                    )
        finally:
            rendezvous.put("done", True)
            if not finished:
                client.cancel()
            try:
                server.get(timeout=180)
            except pending:
                server.cancel()
            except Exception as exc:  # noqa: BLE001 - the client's outcome, already raised or returned, comes first
                print(f"server function: {exc!r}", flush=True)


@app.function(image=client_image, volumes=VOLUMES, timeout=3600, cpu=4.0, memory=16384)
def run_prep(module: str, out: str) -> None:
    subprocess.run(["python", "-m", module, "--out", out], check=True, cwd="/ftcode")
    ft_volume.commit()


_FINALIZE = r"""
import glob, os, re, shutil, sys, yaml
from transformers import AutoTokenizer
out, config = sys.argv[1], sys.argv[2]
ckpts = sorted(glob.glob(f"{out}/train/checkpoint-*"), key=lambda p: int(re.search(r"(\d+)$", p).group(1)))
src = ckpts[-1] if ckpts else f"{out}/train"
final = f"{out}/final"
shutil.rmtree(final, ignore_errors=True)
shutil.copytree(src, final, ignore=shutil.ignore_patterns("optimizer*", "scheduler*", "rng_state*", "global_step*"))
if not os.path.exists(f"{final}/tokenizer_config.json"):
    cfg = yaml.safe_load(open(config))
    AutoTokenizer.from_pretrained(cfg["model_name_or_path"], revision=cfg.get("model_revision")).save_pretrained(final)
print("FINAL", src, "->", final, sorted(os.listdir(final)))
"""


_TOKENIZER = r"""
import os, sys, yaml
from transformers import AutoTokenizer
target, config = sys.argv[1], sys.argv[2]
if not os.path.exists(f"{target}/tokenizer_config.json"):
    cfg = yaml.safe_load(open(config))
    AutoTokenizer.from_pretrained(cfg["model_name_or_path"], revision=cfg.get("model_revision")).save_pretrained(target)
"""


def _merge(out: str, config: str) -> None:
    """A LoRA run's final directory is an adapter; the merge writes a standalone model vLLM serves without LoRA."""
    with open(f"/ftcode/{config}") as fh:
        revision = next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model_revision:")), "")
    merge_cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        f"{out}/final",
        "--output_dir",
        f"{out}/merged",
    ] + (["--base_revision", revision] if revision else [])
    print("$ " + shlex.join(merge_cmd), flush=True)
    subprocess.run(merge_cmd, check=True, cwd="/workspace")
    subprocess.run(["python", "-c", _TOKENIZER, f"{out}/merged", f"/ftcode/{config}"], check=True, cwd="/workspace")


@app.function(image=client_image, gpu="H100", volumes=VOLUMES, timeout=8 * 3600, cpu=8.0, memory=65536)
def run_sft(config: str, tag: str, overrides: list[str], nproc: int, merge: bool) -> None:
    out = f"/ft/runs/{tag}"
    launcher = ["python"] if nproc == 1 else ["torchrun", f"--nproc_per_node={nproc}"]
    cmd = [
        *launcher,
        "scripts/training/sft.py",
        f"/ftcode/{config}",
        f"--output_dir={out}/train",
        "--report_to=none",
        *overrides,
    ]
    print("$ " + shlex.join(cmd), flush=True)
    env_cmd = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && nvidia-smi -L && "
    subprocess.run(["bash", "-lc", env_cmd + shlex.join(cmd)], check=True, cwd="/workspace")
    subprocess.run(["python", "-c", _FINALIZE, out, f"/ftcode/{config}"], check=True, cwd="/workspace")
    if merge:
        _merge(out, config)
    ft_volume.commit()


# A merge needs no GPU: a 30B model's in-memory merge on CPU spares a multi-GPU training container the idle minutes.
@app.function(image=client_image, volumes=VOLUMES, timeout=3 * 3600, cpu=16.0, memory=196608)
def run_merge(config: str, tag: str) -> None:
    _merge(f"/ft/runs/{tag}", config)
    ft_volume.commit()


@app.local_entrypoint()
def main(
    model: str = "",
    revision: str = "",
    adapter: str = "",
    gpu: str = "H100",
    dataset: str = "",
    tag: str = "",
    env_type: str = "exam_qa",
    prompt_field: str = "question",
    answer_field: str = "answer",
    system_prompt: str = "Solve the problem step by step and put your final numeric answer in \\boxed{}. /no_think",
    seeds: str = "0",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    num_examples: int = 0,
    num_samples: int = 1,
    max_workers: int = 128,
    max_model_len: int = 4096,
    max_lora_rank: int = 64,
    save_trajectories: bool = False,
    serve_extra: str = "",
    eval_extra: str = "",
    env_kwargs: str = "",
    post: str = "",
    prep: str = "",
    prep_out: str = "",
):
    if prep:
        run_prep.remote(prep, prep_out)
        return
    if not (model and dataset and tag):
        raise SystemExit("--model, --dataset and --tag are required (or --prep)")
    key = secrets.token_urlsafe(24)
    cmd = _vllm_cmd(model, revision, adapter, key, max_model_len, max_lora_rank, serve_extra)
    eval_args = [
        "--env_type",
        env_type,
        "--dataset",
        dataset,
        "--split",
        "train" if dataset.endswith(".jsonl") else "test",
        "--prompt_field",
        prompt_field,
        "--answer_field",
        answer_field,
        "--id_field",
        "id",
        "--num_examples",
        str(num_examples),
        "--num_samples",
        str(num_samples),
        "--max_workers",
        str(max_workers),
        "--max_turns",
        "1",
        "--temperature",
        str(temperature),
        "--top_p",
        "1.0",
        "--max_tokens",
        str(max_tokens),
        "--env_kwargs",
        json.dumps({"system_prompt": system_prompt, **(json.loads(env_kwargs) if env_kwargs else {})}),
        *shlex.split(eval_extra),
    ]
    seed_list = [int(s) for s in seeds.split(",")]
    summary = _with_server(
        lambda rv: serve_vllm.with_options(gpu=gpu).spawn(cmd, rv, key),
        lambda rv: run_eval.spawn(rv, key, tag, seed_list, eval_args, save_trajectories, post),
    )
    print(json.dumps(summary, indent=1))


@app.local_entrypoint()
def plumbing():
    """CPU only, cents: the vLLM image's container starts (Modal's runtime imports) and reports ``vllm --version``,
    and a fake /v1/models answers through the same tunnel and Dict handshake the GPU path uses."""
    url, info = _with_server(lambda rv: serve_fake.spawn(rv), lambda rv: probe.spawn(rv))
    print(f"PLUMBING OK {url} ({info})")


@app.local_entrypoint()
def sft(
    config: str,
    tag: str,
    gpu: str = "H100",
    nproc: int = 1,
    merge: bool = False,
    overrides: str = "",
    memory: int = 0,
):
    """``modal run ft/modal_eval.py::sft --config ft/<task>/<recipe>.yaml --tag <run> [--nproc 4] [--merge]``: with
    ``--nproc`` above 1, torchrun on that many GPUs (FSDP2); ``--merge`` folds a LoRA adapter into
    ``/ft/runs/<run>/merged``. ``--memory`` (MiB) raises the container's host RAM above 64 GiB, for a model whose
    ranks each load a share on the host."""
    rel = config.removeprefix("ft/")
    gpu_spec = gpu if nproc == 1 else f"{gpu}:{nproc}"
    options = {"gpu": gpu_spec, **({"memory": memory} if memory else {})}
    run_sft.with_options(**options).remote(f"ft/{rel}", tag, shlex.split(overrides), nproc, merge)


@app.local_entrypoint()
def merge(config: str, tag: str):
    """``modal run ft/modal_eval.py::merge --config ft/<task>/<recipe>.yaml --tag <run>``: fold ``/ft/runs/<run>/final``
    (a LoRA adapter) into its base at ``/ft/runs/<run>/merged`` on CPU, as ``sft --merge`` would on the GPU box."""
    run_merge.remote(f"ft/{config.removeprefix('ft/')}", tag)
