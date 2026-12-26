"""Deney takibi, tekrarlanabilirlik (RNG) ve atomik checkpoint yönetimi.

Bu modül her deney için değiştirilemez (immutable) bir klasör oluşturur,
kod anlık görüntüsünü (code_snapshot) saklar, metrikleri CSV ve TensorBoard'a
yazar, atomik checkpoint kaydeder ve merkezi kayıt defterini (registry) günceller.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_token(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unnamed"


def _json_sanitize(obj: Any) -> Any:
    """JSON serileştirme için güvenli dönüştürücü (NaN/Inf -> None, Path -> str, vb.)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_sanitize(dataclasses.asdict(obj))
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, data: Any) -> None:
    sanitized = _json_sanitize(data)
    text = json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _detect_git_commit(root_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _collect_device_info() -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "cuda_available": cuda_available,
        "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "cpu",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
    }
    return info


def set_global_seeds(seed: int) -> None:
    """Python, NumPy ve PyTorch rastgele sayı üreteçlerini sabitler."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_int)
        torch.cuda.manual_seed_all(seed_int)


def get_rng_state() -> dict[str, Any]:
    """Python, NumPy ve PyTorch RNG durumlarını tam devamlılık (resume) için yakalar."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict[str, Any]) -> None:
    """Kaydedilmiş RNG durumlarını güvenli şekilde geri yükler."""
    if not state:
        return
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch" in state and state["torch"] is not None:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.detach().to(device="cpu", dtype=torch.uint8)
        else:
            torch_state = torch.tensor(torch_state, dtype=torch.uint8)
        torch.set_rng_state(torch_state)
    if (
        "torch_cuda" in state
        and state["torch_cuda"] is not None
        and torch.cuda.is_available()
    ):
        try:
            cuda_states = [
                s.detach().to(device="cpu", dtype=torch.uint8)
                if isinstance(s, torch.Tensor)
                else torch.tensor(s, dtype=torch.uint8)
                for s in state["torch_cuda"]
            ]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


class ExperimentTracker:
    """Değiştirilemez deney klasörü, metrik günlüğü, checkpoint ve kayıt defteri yöneticisi."""

    _EXP_NUM_RE = re.compile(r"^exp_(\d+)(?:_|$)")

    def __init__(
        self,
        root_dir: str | Path,
        algo: str,
        tag: str,
        config: dict[str, Any],
        parent_exp: str | None = None,
        seed: int = 42,
        exp_id: str | None = None,
        resume: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.experiments_root = self.root_dir / "experiments"
        self.registry_dir = self.root_dir / "registry"
        self.experiments_root.mkdir(parents=True, exist_ok=True)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        self.algo = str(algo)
        self.tag = str(tag)
        self.config = dict(config) if config is not None else {}
        self.parent_exp = parent_exp
        self.seed = int(seed)
        self.resume = bool(resume)

        if exp_id is None:
            if self.resume:
                raise ValueError("resume=True kullanıldığında mevcut exp_id belirtilmelidir.")
            self.exp_id = self._generate_next_exp_id(self.algo, self.tag)
        else:
            self.exp_id = str(exp_id)

        self._exp_dir = self.experiments_root / self.exp_id
        self._checkpoints_dir = self._exp_dir / "checkpoints"
        self._logs_dir = self._exp_dir / "logs"
        self._tb_dir = self._logs_dir / "tensorboard"
        self._eval_dir = self._exp_dir / "eval_suite"
        self._videos_dir = self._exp_dir / "videos"
        self._code_snapshot_dir = self._exp_dir / "code_snapshot"

        is_fresh = not self._exp_dir.exists()
        if not is_fresh and not self.resume:
            raise FileExistsError(
                f"Deney klasörü zaten mevcut ve değiştirilemez: {self._exp_dir}. "
                "Devam etmek için resume=True kullanın."
            )

        for folder in (
            self._exp_dir,
            self._checkpoints_dir,
            self._logs_dir,
            self._tb_dir,
            self._eval_dir,
            self._videos_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

        manifest_path = self._exp_dir / "manifest.json"
        config_path = self._exp_dir / "config.json"

        if is_fresh or not manifest_path.exists():
            self.manifest: dict[str, Any] = {
                "exp_id": self.exp_id,
                "created_at": _utc_now_iso(),
                "algo": self.algo,
                "tag": self.tag,
                "seed": self.seed,
                "parent_exp": self.parent_exp,
                "git_commit": _detect_git_commit(self.root_dir),
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "device_info": _collect_device_info(),
            }
            _atomic_write_json(manifest_path, self.manifest)
        else:
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if is_fresh or not config_path.exists():
            _atomic_write_json(config_path, self.config)

        # Kod anlık görüntüsü sadece ilk oluşturmada alınır; resume sırasında asla üzerine yazılmaz!
        if is_fresh and not self._code_snapshot_dir.exists():
            self._create_code_snapshot()

        self._tb_writer: Any | None = None
        self._tb_disabled: bool = False

    def _generate_next_exp_id(self, algo: str, tag: str) -> str:
        max_idx = 0
        if self.experiments_root.exists():
            for entry in self.experiments_root.iterdir():
                if not entry.is_dir():
                    continue
                match = self._EXP_NUM_RE.match(entry.name)
                if match:
                    max_idx = max(max_idx, int(match.group(1)))
        next_idx = max_idx + 1
        return f"exp_{next_idx:03d}_{_sanitize_token(algo)}_{_sanitize_token(tag)}"

    def _find_source_tree(self) -> Path | None:
        workspace_src = self.root_dir / "src" / "uav_rl_lab"
        if workspace_src.is_dir():
            return workspace_src
        package_src = Path(__file__).resolve().parents[1]
        if package_src.is_dir() and package_src.name == "uav_rl_lab":
            return package_src
        return None

    def _create_code_snapshot(self) -> None:
        self._code_snapshot_dir.mkdir(parents=True, exist_ok=True)
        src_tree = self._find_source_tree()
        if src_tree is None:
            return
        for py_file in sorted(src_tree.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(src_tree)
            dest = self._code_snapshot_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py_file, dest)

    @property
    def exp_dir(self) -> Path:
        return self._exp_dir

    @property
    def checkpoints_dir(self) -> Path:
        return self._checkpoints_dir

    @property
    def logs_dir(self) -> Path:
        return self._logs_dir

    @property
    def eval_dir(self) -> Path:
        return self._eval_dir

    @property
    def videos_dir(self) -> Path:
        return self._videos_dir

    def _get_tb_writer(self) -> Any | None:
        if self._tb_disabled:
            return None
        if self._tb_writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self._tb_dir))
            except Exception:
                self._tb_disabled = True
                self._tb_writer = None
        return self._tb_writer

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        """Verilen adım için metrikleri metrics.csv dosyasına ve TensorBoard'a yazar."""
        csv_path = self._logs_dir / "metrics.csv"
        row: dict[str, Any] = {
            "step": int(step),
            "timestamp": _utc_now_iso(),
        }
        for key, val in metrics.items():
            if isinstance(val, (int, float, np.number)):
                fval = float(val)
                row[str(key)] = fval if math.isfinite(fval) else ""
            else:
                row[str(key)] = val

        if not csv_path.exists():
            fieldnames = list(row.keys())
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(row)
        else:
            with csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_fields = list(reader.fieldnames or [])
                missing_fields = [k for k in row.keys() if k not in existing_fields]
                if missing_fields:
                    existing_rows = list(reader)
                else:
                    existing_rows = None

            if missing_fields:
                merged_fields = existing_fields + missing_fields
                tmp_path = csv_path.parent / f".{csv_path.name}.tmp.{os.getpid()}"
                try:
                    with tmp_path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=merged_fields, restval="")
                        writer.writeheader()
                        assert existing_rows is not None
                        for old_row in existing_rows:
                            writer.writerow(old_row)
                        writer.writerow(row)
                    os.replace(tmp_path, csv_path)
                finally:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
            else:
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=existing_fields, restval="", extrasaction="ignore")
                    writer.writerow(row)

        tb_writer = self._get_tb_writer()
        if tb_writer is not None:
            for key, val in metrics.items():
                if isinstance(val, (int, float, np.number)):
                    fval = float(val)
                    if math.isfinite(fval):
                        try:
                            tb_writer.add_scalar(str(key), fval, int(step))
                        except Exception:
                            pass

    def save_checkpoint(
        self,
        state: dict[str, Any],
        name: str = "latest.pt",
        is_best: bool = False,
    ) -> Path:
        """Checkpoint dosyasını atomik (tmp -> os.replace) olarak kaydeder."""
        target_path = self._checkpoints_dir / name
        tmp_path = self._checkpoints_dir / f".{name}.tmp.{os.getpid()}"
        try:
            torch.save(state, tmp_path)
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        if is_best and name != "best.pt":
            best_path = self._checkpoints_dir / "best.pt"
            best_tmp = self._checkpoints_dir / f".best.pt.tmp.{os.getpid()}"
            try:
                shutil.copy2(target_path, best_tmp)
                os.replace(best_tmp, best_path)
            finally:
                if best_tmp.exists():
                    try:
                        best_tmp.unlink()
                    except OSError:
                        pass

        return target_path

    def load_checkpoint(
        self,
        name: str = "latest.pt",
        map_location: str = "cpu",
    ) -> dict[str, Any]:
        """Checkpoint dosyasını weights_only=False ile yükler."""
        ckpt_path = self._checkpoints_dir / name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint bulunamadı: {ckpt_path}")
        return torch.load(ckpt_path, map_location=map_location, weights_only=False)

    def save_eval_results(
        self,
        report: dict[str, Any],
        filename: str = "eval_report.json",
    ) -> Path:
        """Değerlendirme raporunu eval_suite klasörüne atomik JSON olarak kaydeder."""
        out_path = self._eval_dir / filename
        _atomic_write_json(out_path, report)
        return out_path

    def close(self) -> None:
        """TensorBoard yazıcısını güvenli şekilde kapatır."""
        if self._tb_writer is not None:
            try:
                self._tb_writer.flush()
                self._tb_writer.close()
            except Exception:
                pass
            finally:
                self._tb_writer = None

    def finalize(self, summary_metrics: dict[str, Any], notes: str = "") -> None:
        """Deneyi sonlandırır, merkezi registry CSV ve Türkçe CHANGELOG.md kayıtlarını günceller."""
        self.close()
        finished_at = _utc_now_iso()

        sanitized_summary = _json_sanitize(summary_metrics or {})
        flat_metrics: dict[str, Any] = {}
        for k, v in sanitized_summary.items():
            if isinstance(v, (dict, list)):
                flat_metrics[str(k)] = json.dumps(v, ensure_ascii=False)
            elif v is None:
                flat_metrics[str(k)] = ""
            else:
                flat_metrics[str(k)] = v

        base_row: dict[str, Any] = {
            "exp_id": self.exp_id,
            "created_at": self.manifest.get("created_at", ""),
            "finished_at": finished_at,
            "algo": self.manifest.get("algo", self.algo),
            "tag": self.manifest.get("tag", self.tag),
            "seed": self.manifest.get("seed", self.seed),
            "parent_exp": self.manifest.get("parent_exp") or "",
            "git_commit": self.manifest.get("git_commit", "unknown"),
            "notes": notes,
        }
        new_row = {**base_row, **flat_metrics}

        self._update_registry_csv(new_row)
        self._append_changelog(finished_at=finished_at, summary_metrics=sanitized_summary, notes=notes)

    def _update_registry_csv(self, new_row: dict[str, Any]) -> None:
        registry_csv = self.registry_dir / "experiment_registry.csv"
        existing_rows: list[dict[str, Any]] = []
        existing_fields: list[str] = []

        if registry_csv.exists():
            with registry_csv.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_fields = list(reader.fieldnames or [])
                existing_rows = list(reader)

        fieldnames = list(existing_fields)
        for key in new_row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

        updated = False
        for idx, row in enumerate(existing_rows):
            if row.get("exp_id") == self.exp_id:
                merged_row = dict(row)
                merged_row.update(new_row)
                existing_rows[idx] = merged_row
                updated = True
                break
        if not updated:
            existing_rows.append(new_row)

        tmp_path = registry_csv.parent / f".{registry_csv.name}.tmp.{os.getpid()}"
        try:
            with tmp_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
                writer.writeheader()
                for row in existing_rows:
                    writer.writerow(row)
            os.replace(tmp_path, registry_csv)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _append_changelog(
        self,
        finished_at: str,
        summary_metrics: dict[str, Any],
        notes: str,
    ) -> None:
        changelog_path = self.registry_dir / "CHANGELOG.md"
        if not changelog_path.exists():
            header = (
                "# UAV_RL_Lab Deney Değişiklik Günlüğü (CHANGELOG)\n\n"
                "Bu dosya `ExperimentTracker.finalize()` tarafından otomatik olarak güncellenir.\n\n"
            )
            changelog_path.write_text(header, encoding="utf-8")

        metric_lines: list[str] = []
        for k, v in summary_metrics.items():
            if isinstance(v, float):
                metric_lines.append(f"`{k}`={v:.4f}")
            else:
                metric_lines.append(f"`{k}`={v}")
        metrics_str = ", ".join(metric_lines) if metric_lines else "Belirtilmedi"

        parent_str = self.manifest.get("parent_exp") or "Yok"
        commit_str = str(self.manifest.get("git_commit", "unknown"))[:12]
        status_label = "Devam Edilen Deney Güncellendi" if self.resume else "Yeni Deney Tamamlandı"

        entry = (
            f"## {self.exp_id} — {status_label}\n"
            f"- **Tamamlanma Zamanı (UTC):** `{finished_at}`\n"
            f"- **Algoritma / Etiket:** `{self.manifest.get('algo', self.algo)}` / `{self.manifest.get('tag', self.tag)}`\n"
            f"- **Tohum (Seed):** `{self.manifest.get('seed', self.seed)}` | "
            f"**Üst Deney (Parent):** `{parent_str}` | **Git Commit:** `{commit_str}`\n"
            f"- **Özet Metrikler:** {metrics_str}\n"
            f"- **Notlar:** {notes.strip() if notes and notes.strip() else '-'}\n\n"
        )
        with changelog_path.open("a", encoding="utf-8") as f:
            f.write(entry)

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
