"""Submit a bounded two-GPU run using a VE job's queue, image and PFS mount."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

API = ["ve", "mlplatform20240701"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", help="Your existing CUDA 12 job on this filesystem"
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=Path("ckpt/gpt_4k_df_1"))
    parser.add_argument("--data", type=Path, default=Path("ckpt/gpt_check/pdb"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--submit", action="store_true", help="Default is a dry run")
    args = parser.parse_args()
    if args.steps <= 0 or args.seconds <= 0:
        parser.error("Use positive step and time limits")
    query = (
        "Result.{ProjectName:ProjectName,Queue:ResourceConfig.ResourceQueueId,"
        "Image:RuntimeConfig.Image.Url,Type:RuntimeConfig.Image.Type,"
        "Framework:RuntimeConfig.Framework,Mount:StorageConfig.Storages[?Type=='Vepfs']}"
    )
    ref = json.loads(
        subprocess.check_output(
            API + ["GetJob", "--Id", args.reference, "--query", query]
        )
    )
    root = Path(__file__).resolve().parents[1]
    if not any(root.is_relative_to(m["MountPath"]) for m in ref["Mount"]):
        parser.error("Reference job must mount this project at the same path")
    train = args.data / "train_codes.npy"
    val = args.data / "val_codes.npy"
    if args.submit:
        for path in (train, val):
            if not (root / path).is_file():
                parser.error(f"Missing {path}")
        if (root / args.output / "state.pkl").exists() != args.resume:
            parser.error("Check output directory and --resume")
    command = [
        "bash",
        "generation_training/ve.sh",
        str(train),
        str(args.output),
        "--valid",
        str(val),
        "--steps",
        str(args.steps),
        "--interval",
        "50",
    ]
    if args.resume:
        command.append("--resume")
    log = shlex.quote(str(args.output) + ".log")
    body = {
        "Name": f"dyz-pst-gpt4k-df1-2gpu-{args.steps}",
        "ProjectName": ref["ProjectName"],
        "DryRun": not args.submit,
        "ResourceConfig": {
            "ResourceQueueId": ref["Queue"],
            "MaxRuntimeSeconds": args.seconds,
            "Roles": [
                {
                    "Name": "worker",
                    "Replicas": 1,
                    "Resource": {
                        "Type": "Preset",
                        "InstanceTypeId": "ml.pni2.14xlarge",
                    },
                }
            ],
        },
        "RuntimeConfig": {
            "Framework": ref["Framework"],
            "Command": f"cd {shlex.quote(str(root))} && {shlex.join(command)} >>{log} 2>&1",
            "Image": {"Type": ref["Type"], "Url": ref["Image"]},
        },
        "StorageConfig": {"Storages": ref["Mount"]},
    }
    result = subprocess.run(
        API + ["CreateJob", "--body", json.dumps(body)], text=True, capture_output=True
    )
    if not args.submit and "DryRunOperation" in result.stderr + result.stdout:
        print("VE dry run passed")
    elif result.returncode:
        raise SystemExit(result.stderr + result.stdout)
    else:
        print(result.stdout)


if __name__ == "__main__":
    main()
