"""Refit one of the physical interval gates and score its complete held-out vector."""
from common import *

import argparse
import subprocess


def run(script,*args):
    subprocess.run([sys.executable,"-B",str(HERE/script),*map(str,args)],cwd=ROOT,check=True)


def prepare(stack,recipe):
    cache=CACHE/stack
    other="t14n" if stack=="t14m" else "t14m"
    run("features.py",stack)
    if not all((CACHE/s/name).exists() for s in (stack,other) for name in ("cross.npy","cross.json")):
        run("cross.py")
    if recipe not in ("physical","cross"):
        run("neighbors.py",stack)
    if recipe not in ("ownership","physical","cross"):
        run("branches.py",stack)
    if recipe not in ("nested","ownership","physical","cross"):
        run("scan_style.py",stack)


def refit(stack,seed,recipe):
    cache=CACHE/stack
    other="t14n" if stack=="t14m" else "t14m"
    prepare(stack,recipe)
    if recipe in ("physical","ownership","style"):
        run("physical.py",stack,seed,recipe)
    elif recipe in ("experts","nested","modes","guard","credit"):
        if recipe in ("modes","guard") and not (cache/f"style_{stack}_{seed}.npy").exists():
            run("physical.py",stack,seed,"style")
        run("set_credit.py" if recipe=="credit" else recipe+".py",stack,seed)
    elif recipe=="blend":
        for component in ("style","experts"):
            if not (cache/f"{component}_{stack}_{seed}.npy").exists():
                refit(stack,seed,component)
        run("blend.py",stack,seed)
    elif recipe=="transport":
        for s in (stack,other):
            if not (CACHE/s/f"style_{s}_{seed}.npy").exists():
                prepare(s,"style")
                run("physical.py",s,seed,"style","--auxiliary")
        if not (cache/"transport.npz").exists():
            run("transport.py","build")
        run("transport.py",stack,seed)
    elif recipe in ("views","router"):
        prepare(other,"style")
        if not (cache/"transport.npz").exists():
            run("transport.py","build")
        run("views.py",stack,"features")
        if recipe=="router":
            if not (cache/f"expert_parts_{seed}.npy").exists():
                run("experts.py",stack,seed)
            run("piece_router.py",stack,seed)
        else:
            run("views.py",stack,seed)
    elif recipe=="cross":
        run("search.py",stack,"cross","--seed",seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe",required=True,choices=["physical","ownership","style","experts","nested","modes",
                                                     "credit","guard","transport","blend","cross","views","router"])
    p.add_argument("--stack",choices=["t14m","t14n"],default="t14m")
    p.add_argument("--seed",type=int,default=73)
    a=p.parse_args()
    refit(a.stack,a.seed,a.recipe)
