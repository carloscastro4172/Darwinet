"""Mutation check: each mutation of the code must make at least one test fail.

  python test/mutation_check.py      (copies the project to a temp dir per mutation)
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

SRC = pathlib.Path(__file__).resolve().parents[1]
TMP = pathlib.Path(tempfile.mkdtemp(prefix="mut_"))
muts = [
 ("src/galapagos_fewshot/split.py", "ss = np.random.SeedSequence([seed, int(bx) + 2**31, int(by) + 2**31])", "ss = np.random.SeedSequence([seed, int(bx) + 2**31])", "test/test_split.py"),
 ("src/galapagos_fewshot/metrics.py", "pe = (cm.sum(0) * cm.sum(1)).sum() / n**2", "pe = (cm.sum(0) ** 2).sum() / n**2", "test/test_metrics.py"),
 ("src/galapagos_fewshot/mapping.py", "mapping = np.where(tot > 0, counts.argmax(1), -1)", "mapping = np.where(tot > 0, counts.argmin(1), -1)", "test/test_discovery_mapping.py"),
 ("src/galapagos_fewshot/fewshot.py", 'MODES = {"input": ("inp.",)', 'MODES = {"input": ("inp.", "norm.")', "test/test_mlp_fewshot.py"),
 ("src/galapagos_fewshot/mlp.py", "return -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()", "return (target * torch.log_softmax(logits, dim=1)).sum(1).mean()", "test/test_mlp_fewshot.py"),
 ("src/galapagos_fewshot/discovery.py", "return int(np.argmax(dist))", "return int(np.argmin(dist))", "test/test_discovery_mapping.py"),
 ("src/galapagos_fewshot/hls.py", '"slope": (0.9778, 1.0053, 0.9765,', '"slope": (0.9778, 1.0053, 0.9756,', "test/test_hls.py"),
 ("src/galapagos_fewshot/fewshot.py", "loss = loss + lam * l2sp_penalty(model, source_state, names)", "loss = loss + 0 * l2sp_penalty(model, source_state, names)", "test/test_mlp_fewshot.py"),
 ("src/run_stage1.py", "Xte, yte = std(refl_all[te_idx]), flat_ref[te_idx].astype(int)", "Xte = std(refl_all[te_idx]); yte = patches.teacher_hard(clusterer, cmap, Xte).astype(int)", "test/test_end_to_end.py"),
 ("src/galapagos_fewshot/data.py", "lab[~ok | (top < purity)] = -1", "lab[~ok] = -1", "test/test_data.py"),
]
caught = 0
for i, (f, old, new, test) in enumerate(muts):
    d = TMP / str(i)
    shutil.copytree(SRC, d, ignore=shutil.ignore_patterns('__pycache__', 'data', 'results'))
    p = d / f; s = p.read_text(); assert old in s, (i, old); p.write_text(s.replace(old, new))
    r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-x', test], cwd=d, capture_output=True, text=True)
    ok = r.returncode != 0
    caught += ok
    print(i, f.split('/')[-1], 'CAUGHT' if ok else 'MISSED', '|', r.stdout.strip().splitlines()[-1])
print(f'caught {caught} of {len(muts)}')
sys.exit(0 if caught == len(muts) else 1)
