import argparse, pathlib, subprocess, sys, shlex

ROOT = pathlib.Path(__file__).resolve().parent

# def run(cmd: str):
#     print(f"\n>>> {cmd}")
#     res = subprocess.run(shlex.split(cmd), cwd=ROOT)
#     if res.returncode !=0:
#         sys.exit(res.returncode)

def run(cmd: str):
    parts = shlex.split(cmd)

    if parts[0] == "python":
        parts[0] = sys.executable

    print(f"\n>>> {subprocess.list2cmdline(parts)}")

    res = subprocess.run(parts, cwd=ROOT)

    if res.returncode != 0:
        sys.exit(res.returncode)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="run a tiny smoke train+sample")
    args = p.parse_args()

# 1- unit tests
run("python -m pytest -q tests/test_tokenizer_bpe.py")
run("python -m pytest -q tests/test_scheduler.py")
run("python -m pytest -q tests/test_resume_shapes.py")
print("\n Part 4 demo")
#2 - optional demo (quick overfit on tiny file)
if args.demo:
    run("python train.py --data ../part_2/tiny.txt --out runs/part4-demo --bpe --vocab_size 8000 --epochs 1 --steps 300 --batch_size 16 --block_size 128 --n_layer 2" \
    " --n_head 2 --n_embd 128 --mixed_precision --grad_accum_steps 2 --log tensorboard")
    run("python sample.py --ckpt runs/part4-demo/model_last.pt --tokens 100 --prompt 'Generate a short story'")

print("\n Part 4 checks complete")