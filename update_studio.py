# -*- coding: utf-8 -*-
"""Huazao Studio updater and offline patch builder (stdlib only)."""
import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

REPO = "wuhuanbuqi/Huazao-Studio"
BRANCH = "main"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/refs/heads/{BRANCH}.zip"
DOWNLOAD_URLS = (
    ARCHIVE_URL,
    f"https://ghfast.top/{ARCHIVE_URL}",
    f"https://gh-proxy.com/{ARCHIVE_URL}",
)

TOP_ALLOW_FILES = {
    "start_web_ui.bat",
    "start_migrated.bat",
    "verify_portable.bat",
    "一键更新.bat",
    "README.md",
    "README.txt",
    "NOTICE.md",
    ".gitignore",
}
ALLOW_DIRS = {"web", "workflows", "system_prompts", "vendor"}
ALLOW_SUBFILES = {"models/README.md"}
TEXT_EXTS = {".py", ".html", ".js", ".css", ".json", ".md", ".txt", ".bat", ".yaml", ".yml"}


def _same_content(dst: Path, data: bytes, rel: PurePosixPath) -> bool:
    try:
        cur = dst.read_bytes()
    except OSError:
        return False
    if cur == data:
        return True
    if rel.suffix.lower() in TEXT_EXTS or rel.name == ".gitignore":
        return cur.replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n")
    return False


def _is_allowed_rel(rel: PurePosixPath) -> bool:
    parts = rel.parts
    if not parts or rel.is_absolute():
        return False
    if any(p in ("", ".", "..", "__pycache__", ".git") for p in parts):
        return False
    if parts[-1].lower().endswith(".pyc"):
        return False
    if len(parts) == 1:
        name = parts[0]
        return name.lower().endswith(".py") or name in TOP_ALLOW_FILES
    if parts[0] in ALLOW_DIRS:
        return True
    return rel.as_posix() in ALLOW_SUBFILES


def _strip_single_root(names):
    top_dirs = {PurePosixPath(n).parts[0] for n in names if PurePosixPath(n).parts}
    if len(top_dirs) == 1:
        root_name = next(iter(top_dirs))
        if all(len(PurePosixPath(n).parts) >= 1 and PurePosixPath(n).parts[0] == root_name for n in names):
            # Only strip if stripping still reveals top-level code like batch_web_server.py
            stripped = {PurePosixPath(*PurePosixPath(n).parts[1:]).as_posix() for n in names if len(PurePosixPath(n).parts) > 1}
            if "batch_web_server.py" in stripped:
                return 1
    return 0


def apply_zip(zip_path: Path, target_root: Path) -> int:
    zip_path = Path(zip_path)
    target_root = Path(target_root).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"未找到补丁文件：{zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        file_infos = [info for info in zf.infolist() if not info.is_dir()]
        raw_names = [info.filename.replace("\\", "/").lstrip("/") for info in file_infos]
        drop_n = _strip_single_root(raw_names)

        candidates = []
        rel_set = set()
        for info, raw in zip(file_infos, raw_names):
            parts = PurePosixPath(raw).parts[drop_n:]
            if not parts:
                continue
            rel = PurePosixPath(*parts)
            rel_str = rel.as_posix()
            rel_set.add(rel_str)
            if _is_allowed_rel(rel):
                candidates.append((info, rel))

        if "batch_web_server.py" not in rel_set or "web/index.html" not in rel_set:
            raise ValueError("压缩包内容不完整（缺少 batch_web_server.py 或 web/index.html），已中止更新。")

        changed = []
        unchanged = 0
        for info, rel in candidates:
            dst = (target_root / Path(*rel.parts)).resolve()
            if not dst.is_relative_to(target_root):
                raise ValueError(f"检测到非法路径，已中止更新：{rel}")
            with zf.open(info, "r") as src_f:
                data = src_f.read()
            if rel.suffix.lower() == ".bat":
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if dst.is_file() and _same_content(dst, data, rel):
                unchanged += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            changed.append(rel.as_posix())
        return changed, unchanged


def online_update(target_root: Path) -> int:
    last_err = None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_zip = Path(tmp) / "huazao_update.zip"
        for url in DOWNLOAD_URLS:
            print(f"正在尝试下载更新包：{url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Huazao-Studio-Updater/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_zip, "wb") as out:
                    shutil.copyfileobj(resp, out)
                size_kb = tmp_zip.stat().st_size / 1024
                print(f"下载完成（{size_kb:.1f} KB），正在校验并安全更新文件...")
                return apply_zip(tmp_zip, target_root)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, zipfile.BadZipFile) as exc:
                last_err = exc
                print(f"当前线路不可用，切换下一线路：{exc}")
    raise RuntimeError(f"在线更新失败，请检查网络或改用离线补丁包：{last_err}")


def pack_patch(source_root: Path, version: str, out_path: Path = None) -> Path:
    source_root = Path(source_root).resolve()
    version = str(version).strip() or "v1.0.0"
    if out_path is None:
        out_path = source_root.parent / f"Huazao-Studio-{version}-更新补丁.zip"
    else:
        out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packed = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(source_root.rglob("*")):
            if not p.is_file():
                continue
            rel = PurePosixPath(p.relative_to(source_root).as_posix())
            if _is_allowed_rel(rel):
                zf.write(p, rel.as_posix())
                packed += 1
    if packed == 0:
        raise RuntimeError("未找到可打包的更新文件。")
    print(f"已生成离线补丁包：{out_path}（包含 {packed} 个文件，大小 {out_path.stat().st_size / 1024:.1f} KB）")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="画造 Studio 一键更新与补丁打包工具")
    parser.add_argument("patch", nargs="?", help="可选：离线补丁 .zip 文件路径（拖拽到 一键更新.bat 上即可）")
    parser.add_argument("--pack", metavar="VERSION", help="开发者专用：生成指定版本号的离线更新补丁包")
    parser.add_argument("--out", help="可选：指定 --pack 输出 zip 路径")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.pack:
        pack_patch(root, args.pack, Path(args.out) if args.out else None)
        return

    print("============================================================")
    print("   画造 Studio 一键更新工具")
    print("   注：仅更新程序代码与页面，不会覆盖模型、API Key 与历史记录")
    print("============================================================")
    if args.patch:
        print(f"使用离线补丁包更新：{args.patch}")
        changed, unchanged = apply_zip(Path(args.patch), root)
    else:
        changed, unchanged = online_update(root)
    if not changed:
        print(f"\n[完成] 当前已经是最新版本（已核对 {unchanged} 个文件，无需更新）。")
    else:
        print(f"\n[成功] 已安全更新 {len(changed)} 个变动文件（{unchanged} 个文件已是最新，已跳过）：")
        for item in changed[:15]:
            print(f"  - {item}")
        if len(changed) > 15:
            print(f"  ... 及其他 {len(changed) - 15} 个文件")
        print("如果工作台当前正在运行，请关闭旧窗口后重新运行 start_web_ui.bat。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[失败] {exc}", file=sys.stderr)
        sys.exit(1)
