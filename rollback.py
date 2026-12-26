#!/usr/bin/env python3
"""UAV_RL_Lab deney listeleme, karşılaştırma (diff) ve güvenli geri yükleme (rollback) aracı.

Orijinal `experiments/` klasörleri kesinlikle değiştirilmez veya silinmez.
Geri yükleme işlemi seçilen deneyin kod anlık görüntüsünü, yapılandırmasını,
manifestini ve istenen checkpoint dosyasını yeni bir hedef klasöre kopyalar.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_dict(v, prefix=key))
        else:
            flat[key] = v
    return flat


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_registry_map(root_dir: Path) -> dict[str, dict[str, str]]:
    registry_csv = root_dir / "registry" / "experiment_registry.csv"
    if not registry_csv.exists():
        return {}
    result: dict[str, dict[str, str]] = {}
    with registry_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exp_id = row.get("exp_id")
            if exp_id:
                result[exp_id] = dict(row)
    return result


def list_experiments(root_dir: str | Path) -> list[dict[str, Any]]:
    """`root_dir/experiments/` altındaki tüm deneyleri özet bilgilerle listeler."""
    root = Path(root_dir).resolve()
    exp_root = root / "experiments"
    if not exp_root.is_dir():
        return []

    registry_map = _load_registry_map(root)
    items: list[dict[str, Any]] = []
    for entry in sorted(exp_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        ckpt_dir = entry / "checkpoints"
        checkpoints = (
            sorted(p.name for p in ckpt_dir.iterdir() if p.is_file() and not p.name.startswith("."))
            if ckpt_dir.is_dir()
            else []
        )
        code_dir = entry / "code_snapshot"
        code_files = (
            sum(1 for p in code_dir.rglob("*.py") if p.is_file())
            if code_dir.is_dir()
            else 0
        )

        items.append(
            {
                "exp_id": manifest.get("exp_id", entry.name),
                "algo": manifest.get("algo", "?"),
                "tag": manifest.get("tag", "?"),
                "seed": manifest.get("seed"),
                "created_at": manifest.get("created_at", ""),
                "parent_exp": manifest.get("parent_exp"),
                "git_commit": manifest.get("git_commit", "unknown"),
                "checkpoints": checkpoints,
                "has_code_snapshot": code_files > 0,
                "code_snapshot_files": code_files,
                "registry": registry_map.get(entry.name, {}),
                "path": str(entry),
            }
        )
    return items


def diff_experiments(root_dir: str | Path, exp_a: str, exp_b: str) -> dict[str, Any]:
    """İki deney arasındaki yapılandırma, manifest, kod ve metrik farklarını hesaplar."""
    root = Path(root_dir).resolve()
    dir_a = root / "experiments" / exp_a
    dir_b = root / "experiments" / exp_b

    if not dir_a.is_dir():
        raise FileNotFoundError(f"Deney bulunamadı: {dir_a}")
    if not dir_b.is_dir():
        raise FileNotFoundError(f"Deney bulunamadı: {dir_b}")

    def _read_json(p: Path) -> dict[str, Any]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    cfg_a = _flatten_dict(_read_json(dir_a / "config.json"))
    cfg_b = _flatten_dict(_read_json(dir_b / "config.json"))
    config_diff: dict[str, dict[str, Any]] = {}
    for key in sorted(set(cfg_a.keys()) | set(cfg_b.keys())):
        va = cfg_a.get(key, "<YOK>")
        vb = cfg_b.get(key, "<YOK>")
        if va != vb:
            config_diff[key] = {"a": va, "b": vb}

    man_a = _read_json(dir_a / "manifest.json")
    man_b = _read_json(dir_b / "manifest.json")
    manifest_diff: dict[str, dict[str, Any]] = {}
    for key in ("algo", "tag", "seed", "parent_exp", "git_commit", "python_version", "torch_version"):
        if man_a.get(key) != man_b.get(key):
            manifest_diff[key] = {"a": man_a.get(key), "b": man_b.get(key)}

    # Kod anlık görüntüsü farkları
    snap_a = dir_a / "code_snapshot"
    snap_b = dir_b / "code_snapshot"
    files_a = (
        {str(p.relative_to(snap_a)): p for p in snap_a.rglob("*.py") if p.is_file()}
        if snap_a.is_dir()
        else {}
    )
    files_b = (
        {str(p.relative_to(snap_b)): p for p in snap_b.rglob("*.py") if p.is_file()}
        if snap_b.is_dir()
        else {}
    )
    added_files = sorted(set(files_b.keys()) - set(files_a.keys()))
    removed_files = sorted(set(files_a.keys()) - set(files_b.keys()))
    changed_files: dict[str, dict[str, Any]] = {}
    for rel in sorted(set(files_a.keys()) & set(files_b.keys())):
        text_a = files_a[rel].read_text(encoding="utf-8", errors="replace").splitlines()
        text_b = files_b[rel].read_text(encoding="utf-8", errors="replace").splitlines()
        if text_a != text_b:
            diff_lines = list(
                difflib.unified_diff(
                    text_a,
                    text_b,
                    fromfile=f"{exp_a}/{rel}",
                    tofile=f"{exp_b}/{rel}",
                    lineterm="",
                )
            )
            added_lines = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
            removed_lines = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
            changed_files[rel] = {
                "added_lines": added_lines,
                "removed_lines": removed_lines,
                "preview": "\n".join(diff_lines[:40]),
            }

    # Kayıt defteri & eval metrik farkları
    registry_map = _load_registry_map(root)
    reg_a = registry_map.get(exp_a, {})
    reg_b = registry_map.get(exp_b, {})
    eval_a = _read_json(dir_a / "eval_suite" / "eval_report.json").get("overall", {})
    eval_b = _read_json(dir_b / "eval_suite" / "eval_report.json").get("overall", {})

    skip_reg_keys = {"exp_id", "created_at", "finished_at", "algo", "tag", "seed", "parent_exp", "git_commit", "notes"}
    metrics_a: dict[str, Any] = {k: v for k, v in reg_a.items() if k not in skip_reg_keys and v != ""}
    metrics_b: dict[str, Any] = {k: v for k, v in reg_b.items() if k not in skip_reg_keys and v != ""}
    for k, v in eval_a.items():
        metrics_a.setdefault(f"eval.{k}", v)
    for k, v in eval_b.items():
        metrics_b.setdefault(f"eval.{k}", v)

    metrics_diff: dict[str, dict[str, Any]] = {}
    for key in sorted(set(metrics_a.keys()) | set(metrics_b.keys())):
        va = metrics_a.get(key)
        vb = metrics_b.get(key)
        delta: float | None = None
        try:
            if va is not None and vb is not None:
                delta = float(vb) - float(va)
        except (TypeError, ValueError):
            delta = None
        if va != vb:
            metrics_diff[key] = {"a": va, "b": vb, "delta": delta}

    return {
        "exp_a": exp_a,
        "exp_b": exp_b,
        "manifest_diff": manifest_diff,
        "config_diff": config_diff,
        "code_diff": {
            "added": added_files,
            "removed": removed_files,
            "changed": changed_files,
        },
        "metrics_diff": metrics_diff,
    }


def restore_experiment(
    root_dir: str | Path,
    exp_id: str,
    target_dir: str | Path,
    checkpoint: str = "best.pt",
) -> dict[str, Any]:
    """Seçilen deneyi orijinal `experiments/` verisine dokunmadan `target_dir` içine geri yükler."""
    root = Path(root_dir).resolve()
    src_exp = (root / "experiments" / exp_id).resolve()
    dest = Path(target_dir).resolve()

    if not src_exp.is_dir():
        raise FileNotFoundError(f"Geri yüklenecek deney klasörü bulunamadı: {src_exp}")

    # Orijinal deney klasörünün içine yazılmasını engelle (değiştirilemezlik koruması)
    if dest == src_exp or src_exp in dest.parents or (root / "experiments") in dest.parents:
        raise ValueError(
            f"Hedef klasör `experiments/` altında olamaz (değiştirilemezlik koruması): {dest}"
        )

    src_ckpt = src_exp / "checkpoints" / checkpoint
    if not src_ckpt.is_file():
        available = (
            sorted(p.name for p in (src_exp / "checkpoints").iterdir() if p.is_file())
            if (src_exp / "checkpoints").is_dir()
            else []
        )
        raise FileNotFoundError(
            f"İstenen checkpoint bulunamadı: {src_ckpt}. Mevcut checkpointler: {available}"
        )

    dest.mkdir(parents=True, exist_ok=True)
    restored_files: list[str] = []
    verified_pairs: list[tuple[Path, Path]] = []

    # 1. code_snapshot/ kopyala
    src_snap = src_exp / "code_snapshot"
    if src_snap.is_dir():
        dest_snap = dest / "code_snapshot"
        if dest_snap.exists():
            shutil.rmtree(dest_snap)
        shutil.copytree(src_snap, dest_snap)
        for src_file in sorted(src_snap.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(src_snap)
                dst_file = dest_snap / rel
                restored_files.append(str(Path("code_snapshot") / rel))
                verified_pairs.append((src_file, dst_file))

    # 2. config.json ve manifest.json kopyala
    for meta_name in ("config.json", "manifest.json"):
        src_meta = src_exp / meta_name
        if src_meta.is_file():
            dst_meta = dest / meta_name
            shutil.copy2(src_meta, dst_meta)
            restored_files.append(meta_name)
            verified_pairs.append((src_meta, dst_meta))

    # 3. İstenen checkpoint kopyala
    dest_ckpt_dir = dest / "checkpoints"
    dest_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dest_ckpt = dest_ckpt_dir / checkpoint
    shutil.copy2(src_ckpt, dest_ckpt)
    restored_files.append(str(Path("checkpoints") / checkpoint))
    verified_pairs.append((src_ckpt, dest_ckpt))

    # Bütünlük doğrulaması (varlık + boyut + SHA256)
    verified = True
    for src_f, dst_f in verified_pairs:
        if not dst_f.is_file():
            verified = False
            break
        if src_f.stat().st_size != dst_f.stat().st_size:
            verified = False
            break
        if _sha256_file(src_f) != _sha256_file(dst_f):
            verified = False
            break

    restore_info = {
        "exp_id": exp_id,
        "source_dir": str(src_exp),
        "target_dir": str(dest),
        "checkpoint": checkpoint,
        "checkpoint_path": str(dest_ckpt),
        "restored_at": datetime.now(timezone.utc).isoformat(),
        "restored_file_count": len(restored_files),
        "restored_files": restored_files,
        "verified": verified,
    }
    (dest / "restore_metadata.json").write_text(
        json.dumps(restore_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if not verified:
        raise RuntimeError(f"Geri yükleme doğrulaması başarısız oldu: {dest}")

    print(
        f"[GERİ YÜKLEME BAŞARILI] Deney '{exp_id}' ({checkpoint}) -> '{dest}' konumuna kopyalandı.\n"
        f"  • Kopyalanan ve SHA-256 doğrulanan dosya sayısı: {len(restored_files)}\n"
        f"  • Checkpoint: {dest_ckpt}\n"
        f"  • Orijinal deney klasörü değiştirilmeden korundu: {src_exp}"
    )
    return restore_info


def _print_list(experiments: list[dict[str, Any]]) -> None:
    if not experiments:
        print("Kayıtlı deney bulunamadı.")
        return
    print(f"Toplam {len(experiments)} deney bulundu:\n")
    for exp in experiments:
        ckpts = ", ".join(exp["checkpoints"]) if exp["checkpoints"] else "Yok"
        parent = exp["parent_exp"] or "-"
        print(
            f"- {exp['exp_id']} | algo={exp['algo']} | tag={exp['tag']} | "
            f"seed={exp['seed']} | parent={parent} | "
            f"snapshot={exp['code_snapshot_files']} .py | checkpoints=[{ckpts}]"
        )


def _print_diff(diff: dict[str, Any]) -> None:
    print(f"=== Deney Karşılaştırması: {diff['exp_a']}  vs  {diff['exp_b']} ===")
    print("\n[Manifest Farkları]")
    if not diff["manifest_diff"]:
        print("  Fark yok.")
    else:
        for k, v in diff["manifest_diff"].items():
            print(f"  - {k}: {v['a']} -> {v['b']}")

    print("\n[Yapılandırma (config.json) Farkları]")
    if not diff["config_diff"]:
        print("  Fark yok.")
    else:
        for k, v in diff["config_diff"].items():
            print(f"  - {k}: {v['a']} -> {v['b']}")

    print("\n[Kod Anlık Görüntüsü Farkları]")
    cd = diff["code_diff"]
    if not cd["added"] and not cd["removed"] and not cd["changed"]:
        print("  Kod farkı yok.")
    else:
        if cd["added"]:
            print(f"  + Eklenen dosyalar: {', '.join(cd['added'])}")
        if cd["removed"]:
            print(f"  - Silinen dosyalar: {', '.join(cd['removed'])}")
        for fname, info in cd["changed"].items():
            print(f"  ~ Değişen: {fname} (+{info['added_lines']} / -{info['removed_lines']} satır)")

    print("\n[Metrik Farkları]")
    if not diff["metrics_diff"]:
        print("  Karşılaştırılabilir metrik farkı yok.")
    else:
        for k, v in diff["metrics_diff"].items():
            delta_s = f" (delta={v['delta']:+.4f})" if v["delta"] is not None else ""
            print(f"  - {k}: {v['a']} -> {v['b']}{delta_s}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UAV_RL_Lab deney listeleme, karşılaştırma (diff) ve güvenli geri yükleme (rollback) CLI."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Proje kök klasörü (varsayılan: bu betiğin bulunduğu klasör).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Tüm kayıtlı deneyleri listeler.",
    )
    parser.add_argument(
        "--diff",
        nargs=2,
        metavar=("EXP_A", "EXP_B"),
        help="İki deney arasındaki yapılandırma, kod ve metrik farklarını gösterir.",
    )
    parser.add_argument(
        "--restore",
        type=str,
        metavar="EXP_ID",
        help="Belirtilen deneyi hedef klasöre güvenli şekilde geri yükler.",
    )
    parser.add_argument(
        "--target",
        type=str,
        metavar="DIR",
        help="--restore işlemi için hedef klasör yolu.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best.pt",
        help="Geri yüklenecek checkpoint dosya adı (varsayılan: best.pt).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (args.list or args.diff or args.restore):
        parser.print_help()
        return 1

    try:
        if args.list:
            exps = list_experiments(args.root)
            _print_list(exps)
        if args.diff:
            diff = diff_experiments(args.root, args.diff[0], args.diff[1])
            _print_diff(diff)
        if args.restore:
            if not args.target:
                parser.error("--restore kullanırken --target DIR belirtilmelidir.")
            restore_experiment(
                root_dir=args.root,
                exp_id=args.restore,
                target_dir=args.target,
                checkpoint=args.checkpoint,
            )
    except Exception as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
