import json
import subprocess

import torch


def read(*args):
    return subprocess.check_output(["ppu-smi", *args], text=True)


def state():
    apps = read("--query-compute-apps=pid", "--format=csv,noheader").strip()
    if apps:
        raise RuntimeError("Other compute jobs present")
    cols = "index,name,memory.total,memory.used,utilization.ppu,power.draw,power.limit,temperature.ppu,clocks.sm,clocks.mem"
    cards = [
        dict(zip(cols.split(","), map(str.strip, x.split(","))))
        for x in read(
            "--query-ppu=" + cols, "--format=csv,noheader,nounits"
        ).splitlines()
    ]
    if len(cards) != 8 or any(float(c["memory.used"]) > 1024 for c in cards):
        raise RuntimeError("Inspect occupancy")
    return cards


if __name__ == "__main__":
    cards = state()
    links = [
        x.split()[:9]
        for x in read("topo", "-m").splitlines()
        if x.strip().startswith("PPU") and "ICN" in x
    ]
    info = read("-q", "-i", "7")
    props = torch.cuda.get_device_properties(7)
    print(
        json.dumps(
            dict(
                cards=cards,
                links=links,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                count=torch.cuda.device_count(),
                logical_units=props.multi_processor_count,
                compatibility=torch.cuda.get_device_capability(7),
                versions=[
                    line
                    for line in info.splitlines()
                    if line.strip().startswith(
                        ("Driver Version", "SDK Version", "HGGC Version")
                    )
                ],
            ),
            indent=2,
        )
    )
