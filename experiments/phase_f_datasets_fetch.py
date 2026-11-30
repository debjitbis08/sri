"""Reproducible fetcher, license checker, and SHA-256 verifier for Phase F external datasets.

Because `data/` is gitignored, a fresh checkout cannot run `experiments/phase_f_datasets.py`
until the four upstream Tier A Phase F datasets are fetched under `data/phase_f/`:

  1. `trait-concept-datasets` (CSLB 2014 + McRae 2005 multi-label property norms)
     https://github.com/cardiffnlp/trait-concept-datasets.git @ 8b38e0a5604727d13516dd6f00ec7b0a2414f0df
  2. `cubam` (Welinder et al. 2010 BlueBirds raw MTurk crowd annotations)
     https://github.com/welinder/cubam.git @ fe5ba700f1adbb489c69af311558d64370d73d36
  3. `kuperman-aoa` (Kuperman et al. 2012 empirical English Age-of-Acquisition norms)
     https://huggingface.co/datasets/StephanAkkerman/English-Age-of-Acquisition @ e3a18bb843650b0441de107a6c17373481c1b365
  4. `tool-games` (Allen, Smith & Tenenbaum 2020 PNAS Virtual Tools 2D JSON worlds)
     https://github.com/k-r-allen/tool-games.git @ 7ecea95efb3d61370779b274292db26728df53ae

Usage (not run automatically by tests):
  # Verify an existing `data/phase_f/` checkout offline (checks licenses + all 41 SHA-256s):
  .venv/bin/python experiments/phase_f_datasets_fetch.py --verify-only

  # Fetch any missing repositories at their exact pinned revisions and verify all 41 SHA-256s:
  .venv/bin/python experiments/phase_f_datasets_fetch.py --fetch
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class DatasetSource:
    name: str
    url: str
    commit: str
    license_note: str
    required_notice_files: tuple[str, ...]


DATASET_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource(
        name="trait-concept-datasets",
        url="https://github.com/cardiffnlp/trait-concept-datasets.git",
        commit="8b38e0a5604727d13516dd6f00ec7b0a2414f0df",
        license_note="Academic research norms (McRae et al. 2005; Devereux et al. 2014 CSLB; Anderson & Camacho-Collados 2022)",
        required_notice_files=("README.md",),
    ),
    DatasetSource(
        name="cubam",
        url="https://github.com/welinder/cubam.git",
        commit="fe5ba700f1adbb489c69af311558d64370d73d36",
        license_note="BSD-3-Clause (Copyright 2011-2012 Peter Welinder, Caltech; see LICENSE.TXT)",
        required_notice_files=("LICENSE.TXT", "README.md"),
    ),
    DatasetSource(
        name="kuperman-aoa",
        url="https://huggingface.co/datasets/StephanAkkerman/English-Age-of-Acquisition",
        commit="e3a18bb843650b0441de107a6c17373481c1b365",
        license_note="Academic research norms (Kuperman, Stadthagen-Gonzalez & Brysbaert 2012, BRM)",
        required_notice_files=("README.md",),
    ),
    DatasetSource(
        name="tool-games",
        url="https://github.com/k-r-allen/tool-games.git",
        commit="7ecea95efb3d61370779b274292db26728df53ae",
        license_note="Academic research benchmark (Allen, Smith & Tenenbaum 2020, PNAS)",
        required_notice_files=("README.md",),
    ),
)


# Exact 41-file SHA-256 manifest locked against all frozen Phase F confirmation reports (656-690).
EXPECTED_SHA256_MANIFEST: dict[str, str] = {
    "trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files/color-attributes.csv": "53aac2efa721d18191a1fc666f6ac3223ceee3f49639a17ae69750c2dd5b3b38",
    "trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files/component-attributes.csv": "47bb20e3793d372f4caf3a09f39c70287964beb849b2c22e5a9bbaebc9ef19cc",
    "trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files/material-attributes.csv": "f882fef3520f0c6afe3a7c6404829f27f9f9b2e61b981808984bef44fcf42806",
    "trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files/shape-and-size-attributes.csv": "8619c35076cc7bbc04e751b78790cb1a1501e718309890683d8d9de22ee1536f",
    "trait-concept-datasets/multi-label-trait-datasets/en-norms-multi-csv-files/tactile-attributes.csv": "f93c172ecbbb80cbc1f0709653c450e69ab94c948999ff61ec99736e4e1a6411",
    "trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files/colour-attributes.csv": "8fa5f1859821c8146c1aa9b5e1274780a87f7059c37fe6745214b3cae0a65415",
    "trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files/component-attributes.csv": "4531fa2032207e4c083bd0c396e6eb2839a196204783c1955cdd4312a95ee8c8",
    "trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files/material-attributes.csv": "4e74dddcade7c5427409d5fc777a6253c7a13516bec0c9e7e3d7b92524b64484",
    "trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files/size-and-shape-attributes.csv": "666d28cdb6f80bd61c55f7e1a22d85d9ffea8a436598e6962df681a8cf6bde1d",
    "trait-concept-datasets/multi-label-trait-datasets/en-mcrae-multi-csv-files/tactile-attributes.csv": "d6e8f41ce8a43c5170e89cb65cb132d1c8de4d061b957d78ba2381756d1d4ba9",
    "cubam/demo/bluebirds/gt.yaml": "c9eb769c845ca99495a07b5c28c4290c78436fd8eac65c0747736c4ef8126340",
    "cubam/demo/bluebirds/labels.yaml": "8b1b28e4b869b19bb03beac476c7073149cef784f9524ebe17380a1292a6126c",
    "kuperman-aoa/en.aoa.csv": "0f9e3ed9d3763a9b493dcdb33ab0988764e7b56c04661b6e5975362ad1f8e744",
    "tool-games/environment/Trials/Original/Basic.json": "bf449c5baa8d1be02f0893e51cd95ae560d42e3a64f65f9df263ab335ad60465",
    "tool-games/environment/Trials/Original/Bridge.json": "1f2bf8a5a98b21ee513abe03c90f98375212bb0628f44b5d4a6c7ab390dce8bd",
    "tool-games/environment/Trials/Original/Catapult.json": "cd882806c6935f429a3d9afac7492b201c48fc7ddae594b3a7352d90b1cfbcba",
    "tool-games/environment/Trials/Original/Chaining.json": "db51f3051ed7a491dbf265eb2ee6c7ca9ff2289290105cb91c04c8f4421bb484",
    "tool-games/environment/Trials/Original/Falling_A.json": "8dc6540bf693b35b7ab050e765c31c23a0b8a6cecd2cc0e6c78aef68b8e924da",
    "tool-games/environment/Trials/Original/Falling_B.json": "22bb9712677e9af6235cb2564a55cc7bfe8ab92205f8b309a9d04c2aeb5608ef",
    "tool-games/environment/Trials/Original/Gap.json": "e5fd841dbdf67a2ca7084b4759080d74094899759c77d297e7b1b6bc02e80394",
    "tool-games/environment/Trials/Original/Launch_A.json": "eeb10c0585e7d9d4bc4c4a8b81f678d97ce1a125113768fb92c488243fdc93d3",
    "tool-games/environment/Trials/Original/Launch_B.json": "8994e0596d9906af2d547e07bd46abfbe4251632a97a38ee4cb5fd9c9c213d80",
    "tool-games/environment/Trials/Original/Prevention_A.json": "97323d78975d9f004948d5c9d8f244d29dd5edb396811c6741fc5a3f7b07220c",
    "tool-games/environment/Trials/Original/Prevention_B.json": "b513565ca02536f58db405d084004b956bd1eaee19c59f6a38eb22a075b7f519",
    "tool-games/environment/Trials/Original/SeeSaw.json": "fe1d748374ec257baffe7089414939892f73bb4198227e1b5a69484e697d3cad",
    "tool-games/environment/Trials/Original/Shafts_A.json": "92e1b7614a00a2966f4ab5c991b11032d4646e6a8605e3476362b0ca1067883d",
    "tool-games/environment/Trials/Original/Shafts_B.json": "dff050ee00e041fc60a631e1a7476d234848e99428b3b7326c5c20785e7cbdaa",
    "tool-games/environment/Trials/Original/Table_A.json": "29d0d5907cc44e9e0610ca9878105da9cfd642508a083ebe760c08ea99ff8d69",
    "tool-games/environment/Trials/Original/Table_B.json": "f2ddbc055db6337a5693aff66d6dad2fc3ffda828023a3589a741d7048440e0c",
    "tool-games/environment/Trials/Original/Unbox.json": "c04b00a49e56ec8bef4336ed331c650e27c31fb854a79021531d833002837cee",
    "tool-games/environment/Trials/Original/Unsupport.json": "77960dc44986f93721887a210050c37a7c20d12f91e23fa68ca2d2ef6605ed99",
    "tool-games/environment/Trials/Validation/Balance.json": "977ebeff5b9029ca775cae60abad4b67b40ddaab4213096aff0e10f687328eca",
    "tool-games/environment/Trials/Validation/Basic_v2.json": "a4e94fd335b05fd7f3f39d9ed11cb303f115c5711f197cb4a15b96542622a82a",
    "tool-games/environment/Trials/Validation/Collapse.json": "d7238f646bbbfeeea4e55dd01390bd9ca9cad6a408e813b7733a8223d3bd4b35",
    "tool-games/environment/Trials/Validation/Falling_v2.json": "723531638364b7197ceea1014939e20a6b26535ff6d8938e589ff3f62a7f1906",
    "tool-games/environment/Trials/Validation/Launch_v2.json": "0bf93cf44b5873863923b58c1c78ead6cd650aed23abda028c340e5bd778d0af",
    "tool-games/environment/Trials/Validation/Remove.json": "d3e8c13e69e48476f3c82e2e81b8673ac5643e181a0179aa7a6058ba8baf2d82",
    "tool-games/environment/Trials/Validation/Shove.json": "9f25205d496641062b4551b9d7a0ba8bb344e73659fc315e8183958721d6e2f4",
    "tool-games/environment/Trials/Validation/Spiky.json": "4173af8a5c33109d271d063dd7572be240620609d86ddfefeb0495aecf313c22",
    "tool-games/environment/Trials/Validation/Table_v2.json": "d54c4ca1e3092c5754d212cd40e6a957f19c55b631587ba27ad55f9fce63964f",
    "tool-games/environment/Trials/Validation/Trap.json": "cd88253258e20a574e09c7ea4d1de0ac6d1bdbf3233a96354af08c93fa9a6e78",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_sources(data_dir: Path) -> None:
    """Clone missing dataset repos and checkout exact pinned commits."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for src in DATASET_SOURCES:
        dest = data_dir / src.name
        if not dest.exists():
            print(f"[fetch] Cloning {src.name} from {src.url} ...")
            subprocess.run(["git", "clone", src.url, str(dest)], check=True)
        print(f"[fetch] Checking out {src.name} @ {src.commit[:12]} ...")
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", src.commit], check=True)


def verify_datasets(data_dir: Path, *, check_git_commits: bool = True) -> tuple[bool, list[str]]:
    """Verify upstream notices/licenses, optional git commit pins, and all 41 SHA-256 hashes."""
    errors: list[str] = []

    for src in DATASET_SOURCES:
        dest = data_dir / src.name
        if not dest.exists():
            errors.append(f"MISSING_DIR: {dest}")
            continue
        for nf in src.required_notice_files:
            if not (dest / nf).exists():
                errors.append(f"MISSING_NOTICE: {dest / nf}")
        if check_git_commits and (dest / ".git").exists():
            try:
                head = subprocess.check_output(
                    ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
                ).strip()
                if head != src.commit:
                    errors.append(
                        f"COMMIT_MISMATCH: {src.name} HEAD={head} expected={src.commit}"
                    )
            except subprocess.CalledProcessError as exc:
                errors.append(f"GIT_CHECK_FAILED: {src.name} ({exc})")

    for rel_path, expected_sha in sorted(EXPECTED_SHA256_MANIFEST.items()):
        fpath = data_dir / rel_path
        if not fpath.exists():
            errors.append(f"MISSING_FILE: {fpath}")
            continue
        actual = sha256_file(fpath)
        if actual != expected_sha:
            errors.append(f"SHA256_MISMATCH: {rel_path} actual={actual} expected={expected_sha}")

    return (len(errors) == 0), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and SHA-256 verify Phase F external datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase_f"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify licenses and SHA-256 manifest without network access.")
    mode.add_argument("--fetch", action="store_true", help="Clone/checkout pinned upstream commits, then verify.")
    parser.add_argument("--skip-git-check", action="store_true", help="Skip git HEAD commit verification.")
    args = parser.parse_args(argv)

    if args.fetch:
        fetch_sources(args.data_dir)

    print("Phase F dataset provenance & licenses:")
    for src in DATASET_SOURCES:
        print(f"  - {src.name} @ {src.commit[:12]}: {src.license_note}")

    ok, errors = verify_datasets(args.data_dir, check_git_commits=not args.skip_git_check)
    if not ok:
        print(f"\nVERIFICATION FAILED ({len(errors)} issues):", file=sys.stderr)
        for err in errors:
            print(f"  * {err}", file=sys.stderr)
        return 1

    print(
        f"\nVERIFICATION PASSED: {len(DATASET_SOURCES)}/4 repos & notices + "
        f"{len(EXPECTED_SHA256_MANIFEST)}/{len(EXPECTED_SHA256_MANIFEST)} SHA-256 hashes verified under {args.data_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
