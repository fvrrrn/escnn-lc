#!/usr/bin/env zsh
# All commands run from the local terminal. Login is interactive, GPU is requested by start.
# ./colab.sh login; ./colab.sh start; ./colab.sh setup; ./colab.sh smoke
# ./colab.sh run; ./colab.sh download; ./colab.sh stop
set -euo pipefail
# uv-managed Python needs the system CA bundle for Colab WebSocket TLS on NixOS.
if [[ -z ${SSL_CERT_FILE:-} && -f /etc/ssl/certs/ca-certificates.crt ]]; then
  export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
fi
cd "${0:A:h}"
cli=${COLAB_CLI:-${HOME}/.local/bin/colab}
session=${COLAB_SESSION:-gcnn}
identity=${COLAB_IDENTITY:-${HOME}/.ssh/gcnn_colab}
remote() {
  "$cli" ssh -s "$session" -i "$identity" -- "$@"
}
case ${1:-help} in
  login) "$cli" sessions ;;
  start) "$cli" new -s "$session" --gpu T4 ;;
  status) "$cli" status -s "$session" ;;
  upload|setup)
    tar -cf - pyproject.toml uv.lock .python-version main.py |
      remote 'mkdir -p /content/gcnn && tar -xf - -C /content/gcnn'
    if [[ $1 == setup ]]; then
      remote 'command -v uv >/dev/null || python -m pip install uv'
      remote uv sync --directory /content/gcnn --locked --no-group cpu --group cuda
      remote /content/gcnn/.venv/bin/python -c \
        'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
    fi
    ;;
  check|smoke|run|resume|baseline)
    mode=$1
    shift
    args=("$mode")
    [[ $mode == resume ]] && args=(run --resume)
    output=/content/gcnn/artifacts/ablation_runs/colab_run
    [[ $mode == baseline ]] && output=/content/gcnn/artifacts/ablation_runs/baseline
    [[ $mode == smoke ]] && output=/content/gcnn/artifacts/ablation_runs/smoke_$(date +%Y%m%d_%H%M%S)
    remote /content/gcnn/.venv/bin/python -u /content/gcnn/main.py ablation \
      "${args[@]}" --device cuda --output "$output" "$@"
    ;;
  download)
    mkdir -p artifacts/archives
    target="artifacts/archives/colab_results_$(date +%Y%m%d_%H%M%S).tar.gz"
    remote 'if [ -d /content/gcnn/artifacts/ablation_runs ]; then tar -czf - -C /content/gcnn/artifacts ablation_runs; else tar -czf - -C /content/gcnn ablation_runs; fi' > "$target"
    print "Saved $target"
    ;;
  stop) "$cli" stop -s "$session" ;;
  pretrained)
    shift
    remote /content/gcnn/.venv/bin/python -u /content/gcnn/main.py intervention \
      --device cuda --output "/content/gcnn/artifacts/ablation_runs/pretrained_$(date +%Y%m%d_%H%M%S)" "$@"
    ;;
  optimized)
    shift
    args=(optimized "$@")
    quoted_args=("${(@q)args}")
    remote "cd /content/gcnn && .venv/bin/python -u main.py ${(j: :)quoted_args}"
    ;;
  *) print 'Usage: zsh colab.sh {login|start|setup|upload|check|smoke|run|resume|baseline|pretrained|optimized|status|download|stop}' ;;
esac
