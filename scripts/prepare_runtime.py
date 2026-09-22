#!/usr/bin/env python3
"""Install the custom observation widget into a clean isolated data directory."""

import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "engine", type=Path, help="Extracted Recoil 2026.07.04 directory"
    )
    parser.add_argument("data", type=Path, help="Isolated engine write directory")
    args = parser.parse_args()
    engine, data = args.engine.resolve(), args.data.resolve()
    if not (engine / "spring-headless").is_file():
        parser.error(f"spring-headless not found in {engine}")
    config = data / "LuaUI/Config/BYAR.lua"
    if config.exists():
        parser.error(f"Existing configuration would be overwritten: {config}")
    for name in ("base", "fonts"):
        if not (engine / name).is_dir():
            parser.error(f"Engine directory is missing {name}")
    for name in ("maps", "demos", "LuaUI/Widgets", "LuaUI/Config"):
        (data / name).mkdir(parents=True, exist_ok=True)
    for name in ("base", "fonts"):
        target = data / name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(engine / name, target_is_directory=True)
    source = Path(__file__).resolve().parents[1] / "lua"
    shutil.copy2(source / "bar_proof_common.lua", data)
    shutil.copy2(source / "bar_state_command_proof_widget.lua", data / "LuaUI/Widgets")
    config.write_text(
        "return {allowUserWidgets=true, "
        "order={['BAR State Command Proof Widget']=1}, data={}}\n",
        encoding="utf-8",
    )
    print(f"Installed observation widget in {data}")


if __name__ == "__main__":
    main()
