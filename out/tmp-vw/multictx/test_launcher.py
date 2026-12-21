"""CPU-only launcher checks; Docker is stubbed and all inputs are synthetic."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import common as c
import pytest

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    ("scenario", "rc", "calls"),
    [
        ("gone", 0, ["name", "id"]),
        ("renamed", 0, ["name", "id", "stop", "name", "id", "rm-name", "rm-id", "name", "id"]),
        ("offline", 9, ["name", *(["name", "rm-name", "rm-id"] * 5), "name"]),
    ],
)
def test_teardown(tmp_path, scenario, rc, calls):
    cid = tmp_path / "cid"
    cid.write_bytes(b"f" * 64)  # Docker writes no trailing newline.
    state = tmp_path / "state"
    if scenario == "renamed":
        state.touch()
    script = r"""
        source "$1"
        CID=$2 STATE=$3 SCENARIO=$4 NAME=multictx-stub
        nap() { :; }
        docker() {
            case "$1" in
                ps)
                    if [[ $6 = name=* ]]; then
                        echo name >&2
                        [[ $SCENARIO != offline ]]
                    else
                        [[ $6 = "id=$(< "$CID")" ]] || return 88
                        echo id >&2
                        if [[ -e $STATE ]]; then printf '%s\n' "${6#id=}"; fi
                    fi
                    ;;
                *) return 88 ;;
            esac
        }
        docker_bounded() {
            shift
            case "$1:$*" in
                stop:*) echo stop >> "$CID.calls" ;;
                'rm:rm -f multictx-stub') echo rm-name >> "$CID.calls" ;;
                rm:*)
                    [[ $3 = "$(< "$CID")" ]] || return 88
                    echo rm-id >> "$CID.calls"
                    rm -f "$STATE"
                    ;;
                *) docker "$@" 2>> "$CID.calls" ;;
            esac
        }
        teardown
    """
    proc = subprocess.run(
        ["bash", "-uc", script, "_", HERE / "container.sh", cid, state, scenario],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == rc
    assert cid.with_suffix(".calls").read_text().splitlines() == calls
    assert ("removal not verified" in proc.stderr) == bool(rc)


def test_cmd_requires_and_mounts_explicit_superset(tmp_path, monkeypatch, capsys):
    root = tmp_path / "screen"
    root.mkdir()
    superset = tmp_path / "campaign.ninfer"
    superset.touch()
    monkeypatch.setattr(c, "PRIVATE", tmp_path)
    monkeypatch.syspath_prepend(str(HERE.parent))
    import max_profile as mp

    image_id = "sha256:" + "e" * 64
    monkeypatch.setattr(mp, "runner_image", lambda _args: image_id)
    command = HERE / "cmd.py"
    argv = [str(command), str(root), "test-arm", "decomp", "--cpu-check"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(command), run_name="__main__")
    assert error.value.code == 2
    assert "--superset" in capsys.readouterr().err
    assert not (root / "work").exists()

    monkeypatch.setattr(sys, "argv", [*argv, "--superset", str(superset)])
    runpy.run_path(str(command), run_name="__main__")
    cmd = json.loads(capsys.readouterr().out)
    assert [arg for arg in cmd if arg.endswith(":/input/superset.ninfer:ro")] == [
        f"{superset}:/input/superset.ninfer:ro"
    ]
    assert f"{root / 'work'}:/qualification:rw" in cmd
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert image_id in cmd and "--device" not in cmd
    assert cmd[-1] == "--check"
