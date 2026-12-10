#!/usr/bin/env bash
#
# bootstrap-remote.sh -- provision a fresh Lambda Labs GPU instance for this repo.
#
#   scp scripts/bootstrap-remote.sh lambda:~/ && ssh lambda 'bash ~/bootstrap-remote.sh'
#
# Assumes a stock Lambda image (Ubuntu + Lambda Stack). Only the NVIDIA kernel
# driver is used from it; pixi supplies MAX/Mojo.
#
# Cloning over SSH needs the lambda Host block in ~/.ssh/config to set
# `ForwardAgent yes` (and a loaded key locally). Set REPO_URL to the https://
# form instead if you'd rather not forward the agent.
set -euo pipefail

REPO_URL="${REPO_URL:-git@github.com:MarioDanielPanuco/Computational-Genomics-Mojo.git}"
REPO_DIR="${REPO_DIR:-$HOME/genomics}"

echo "==> pixi"
if ! command -v pixi >/dev/null 2>&1; then
    curl -fsSL https://pixi.sh/install.sh | bash
    echo 'export PATH="$HOME/.pixi/bin:$PATH"' >> ~/.bashrc
fi
export PATH="$HOME/.pixi/bin:$PATH"

echo "==> tmux"
command -v tmux >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y tmux; }

echo "==> checkout"
if [ -d "$REPO_DIR/.git" ]; then
    git -C "$REPO_DIR" fetch --all && git -C "$REPO_DIR" pull --ff-only
else
    git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

echo "==> fixtures"
# tests/fixtures/*.fasta is gitignored, so a fresh clone has none of the real
# genomes and test-real-data fails on a missing file. Refetch from NCBI.
if [ ! -f tests/fixtures/sars_cov2.fasta ]; then
    (cd tests/fixtures && bash download.sh)
fi

echo "==> env (locked)"
# --locked is load-bearing HERE ABOVE ALL. pixi.toml says `max = "*"`; the pin
# to the April 2026 nightly (max-26.3.0.dev2026040105) lives only in pixi.lock.
# A bare `pixi install` re-solves against max-nightly and pulls a months-newer
# Mojo whose syntax has diverged (see docs/MOJO_VERSION.md) -- the kernels stop
# compiling and it looks like the code broke. --locked fails loudly instead.
pixi install --locked

echo "==> GPU check"
# Kernels are only typechecked/instantiated when actually launched, so a build
# proves nothing. test_gpu_parity.mojo launches every kernel and checks it
# against the CPU reference. Run it before trusting ANY number from this box:
# it is also how you find out whether moving off Blackwell (this box is an
# RTX 5080 / sm_120; Lambda is typically A100 sm_80 or H100 sm_90) changed
# anything. Note there is no LD_LIBRARY_PATH=/usr/lib/wsl/lib here -- that
# prefix is a WSL-only driver-path fix and is meaningless on native Linux.
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
pixi run test-gpu

cat <<EOF

ready. GPU parity is green on this instance. Benchmark with:

    cd $REPO_DIR
    tmux new -s bench
    BENCH_HOST=\$(nvidia-smi --query-gpu=name --format=csv,noheader | tr ' ' '-') ./benchmarks/record.sh

from your laptop, afterwards:

    pixi run pull-bench

and when you're done, stop paying for it:

    sudo shutdown -h now
EOF
