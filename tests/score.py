"""Compare scoring against the fixed eager probe."""
import array
import math
from pathlib import Path
import subprocess
import sys


def check(binary, config, probe):
    scores = array.array("f")
    scores.frombytes(probe[-248320*4:])
    assert len(scores) == 248320
    peak = max(scores)
    loss = (peak - scores[248044]) + math.log(math.fsum(math.exp(x - peak) for x in scores))
    prompt = b"The<|endoftext|>"
    args = ["--config", config, "--cache-mib", "32", "--special"]
    ids = subprocess.check_output([binary, "encode", *args], input=prompt)
    assert ids.split() == [b"760", b"248044"]
    result = subprocess.check_output(
        ["scripts/guarded.sh", binary, "score", *args, "--count", "1"], input=prompt
    )
    fields = dict(field.split("=") for field in result.decode().split())
    assert set(fields) == {"tokens", "top1_correct", "mean_nll"}
    assert int(fields["tokens"]) == 1
    assert int(fields["top1_correct"]) == int(scores.index(peak) == 248044)
    assert math.isclose(float(fields["mean_nll"]), loss, rel_tol=1e-8, abs_tol=1e-8)
    print("Full-vocabulary suffix score matched fixed probe")


if __name__ == "__main__":
    # No files or output containing logits, predictions, or the input text.
    binary, config = sys.argv[1:]
    probe = subprocess.check_output(
        ["scripts/guarded.sh", binary, "probe", "--cache-mib", "32", "--config", config]
    )
    assert len(probe) == 1440 + 248320 * 4
    check(binary, config, probe)
    subprocess.run([sys.executable, str(Path(__file__).with_name("reference.py")), config],
                   input=probe, check=True)
