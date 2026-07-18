"""
Usage
-----
    python witsml_to_parquet.py [ASSETS_DIR] [-o OUTPUT_DIR]

Output Defaults:
    ASSETS_DIR  = ./Assets
    OUTPUT_DIR  = ./data

Usage Example in my PC:
    For all sections:
        python witsml_to_parquet.py Assets/ -o data/

    For one specific section:
        python witsml_to_parquet.py Assets/ -o data/ --only F-15_8.5
"""

import argparse
import json
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timezone

try:
    import pandas as pd
    import pyarrow
except ImportError as e:
    print(f"Missing dependency: {e}\n  pip install pandas pyarrow")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Folder-name pattern helpers
# ---------------------------------------------------------------------------
_SECTION_RE = re.compile(r"(\d+\.?\d*)\s*in", re.IGNORECASE)
_WELL_RE = re.compile(r"F-\d+", re.IGNORECASE)
_WELL_FROM_NAME_RE = re.compile(r"F-?\d+", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _find(element, path):
    for child in element:
        if child.tag.endswith("}" + path) or child.tag == path:
            return child
    return None

def _findall(element, path):
    return [c for c in element if c.tag.endswith("}" + path) or c.tag == path]

def _text(el, default=""):
    return (el.text or "").strip() if el is not None else default

def _parse_csv_list(text):
    """Split a comma-separated string into a stripped list."""
    return [v.strip() for v in text.split(",")] if text else []

def _deduplicate_names(names):
    seen = {}
    result = []
    for name in names:
        if name not in seen:
            seen[name] = 0
            result.append(name)
        else:
            seen[name] += 1
            result.append(f"{name}_{seen[name]}")
    return result

def _detect_delimiter(raw_lines, expected_cols):
    sample = [l.strip() for l in raw_lines if l.strip()][:10]
    if not sample:
        return ","
    comma_matches = sum(1 for l in sample if len(l.split(",")) == expected_cols)
    if comma_matches >= max(1, round(len(sample) * 0.7)):
        return ","
    return None  # whitespace fallback

def _parse_log(log_el):
    meta = {}
    for key in ("nameWell", "nameWellbore", "name", "indexType", "indexCurve",
                "serviceCompany", "runNumber", "pass", "creationDate",
                "startDateTimeIndex", "endDateTimeIndex", "direction"):
        el = _find(log_el, key)
        if el is not None:
            meta[key] = _text(el)

    curve_unit_map = {}
    curve_null_map = {}
    for info in _findall(log_el, "logCurveInfo"):
        mnem_el = _find(info, "mnemonic")
        if mnem_el is None:
            continue
        mnem = _text(mnem_el)
        curve_unit_map[mnem] = _text(_find(info, "unit"))
        null_el = _find(info, "nullValue")
        if null_el is not None and _text(null_el):
            curve_null_map[mnem] = _text(null_el)

    # --- logData ---
    log_data_el = _find(log_el, "logData")
    if log_data_el is None:
        mnemonics = list(curve_unit_map.keys()) or [meta.get("indexCurve", "INDEX")]
        units = [curve_unit_map.get(m, "") for m in mnemonics]
        return {"metadata": meta, "columns": mnemonics, "units": units,
                "null_values": curve_null_map, "data": []}

    mnemonic_list_el = _find(log_data_el, "mnemonicList")
    unit_list_el = _find(log_data_el, "unitList")

    if mnemonic_list_el is not None and _text(mnemonic_list_el):
        mnemonics = _parse_csv_list(_text(mnemonic_list_el))
        if unit_list_el is not None and _text(unit_list_el):
            units = _parse_csv_list(_text(unit_list_el))
            while len(units) < len(mnemonics):
                units.append("")
        else:
            units = [curve_unit_map.get(m, "") for m in mnemonics]
    elif curve_unit_map:
        mnemonics = list(curve_unit_map.keys())
        units = [curve_unit_map[m] for m in mnemonics]
    else:
        mnemonics = [meta.get("indexCurve", "INDEX")]
        units = [""]

    mnemonics = _deduplicate_names(mnemonics)
    expected_cols = len(mnemonics)

    raw_lines = []
    for data_el in _findall(log_data_el, "data"):
        raw = _text(data_el)
        if raw:
            raw_lines.extend(raw.splitlines())

    delimiter = _detect_delimiter(raw_lines, expected_cols)

    data_rows = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        if delimiter == ",":
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = re.split(r"[\t ]+", line)

        if len(parts) < expected_cols:
            parts += [""] * (expected_cols - len(parts))
        elif len(parts) > expected_cols:
            parts = parts[:expected_cols]
        data_rows.append(parts)

    return {
        "metadata": meta,
        "columns": mnemonics,
        "units": units,
        "null_values": curve_null_map,
        "data": data_rows,
    }

def parse_witsml_logs(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    if root.tag.endswith("}logs") or root.tag == "logs":
        log_elements = _findall(root, "log")
    elif root.tag.endswith("}log") or root.tag == "log":
        log_elements = [root]
    else:
        log_elements = [e for e in root.iter()
                        if e.tag.endswith("}log") or e.tag == "log"]
        if not log_elements:
            raise ValueError(f"No <log> element found. Root tag: {root.tag}")

    return [_parse_log(el) for el in log_elements]

def _extract_section(text: str) -> str:
    """Return section diameter (e.g. '8.5') from a folder/log name, or 'unknown'."""
    m = _SECTION_RE.search(text)
    return m.group(1) if m else "unknown"


def _extract_well(text: str) -> str:
    m = _WELL_RE.search(text)
    return m.group(0).upper() if m else text


def _well_from_xml_name(witsml_name: str) -> str:
    m = _WELL_FROM_NAME_RE.search(witsml_name)
    if m:
        raw = m.group(0).upper()
        return raw if raw.startswith("F-") else "F-" + raw.lstrip("F")
    return witsml_name

# ---------------------------------------------------------------------------
# Asset-folder discovery
# ---------------------------------------------------------------------------
def discover_groups(assets_dir: Path) -> list[dict]:
    groups: dict[tuple, list[Path]] = {}

    # --- Case A: organised well folders ---
    for entry in sorted(assets_dir.iterdir()):
        if not entry.is_dir() or not _WELL_RE.match(entry.name):
            continue
        well = _extract_well(entry.name)

        for section_dir in sorted(entry.iterdir()):
            if not section_dir.is_dir():
                continue
            section = _extract_section(section_dir.name)
            xml_files = sorted(section_dir.rglob("*.xml"))
            if xml_files:
                groups.setdefault((well, section), []).extend(xml_files)

    # --- Case B: loose XMLs at assets root ---
    root_xmls = sorted(assets_dir.glob("*.xml"))
    if root_xmls:
        well, section = _sniff_well_section(root_xmls[0])
        groups.setdefault((well, section), []).extend(root_xmls)

    return [
        {"well": w, "section": s, "xml_files": sorted(set(files), key=lambda p: p.name)}
        for (w, s), files in sorted(groups.items())
    ]


def _sniff_well_section(xml_path: Path) -> tuple[str, str]:
    """Read one XML file quickly to learn its well + section."""
    try:
        parsed = parse_witsml_logs(xml_path)
        if parsed:
            meta = parsed[0]["metadata"]
            well = _well_from_xml_name(meta.get("nameWell", "Unknown"))
            section = _extract_section(meta.get("name", "unknown"))
            return well, section
    except Exception:
        pass
    return "Unknown", "unknown"


# ---------------------------------------------------------------------------
# Single-file → DataFrame
# ---------------------------------------------------------------------------
def _xml_to_df(xml_path: Path) -> list[pd.DataFrame]:
    parsed = parse_witsml_logs(xml_path)
    frames = []

    for log in parsed:
        if not log["data"]:
            continue

        mnemonics = log["columns"]
        null_vals = log["null_values"]
        idx_type = log["metadata"].get("indexType", "")
        idx_curve = log["metadata"].get("indexCurve", "")

        df = pd.DataFrame(log["data"], columns=mnemonics)

        for mnem, null_str in null_vals.items():
            if mnem in df.columns:
                df[mnem] = df[mnem].replace(null_str, pd.NA)

        # Always replace -999.25 (Null handling)
        df = df.replace("-999.25", pd.NA)

        if idx_curve in df.columns:
            if "time" in idx_type.lower():
                dt = pd.to_datetime(df[idx_curve], errors="coerce", utc=True)
                df[idx_curve] = dt.dt.tz_localize(None)
            else:
                df[idx_curve] = pd.to_numeric(df[idx_curve], errors="coerce")

        for col in df.columns:
            if col == idx_curve:
                continue
            if df[col].dtype == object:
                converted = pd.to_numeric(df[col], errors="coerce")
                valid_before = df[col].replace("", pd.NA).notna().sum()
                valid_after = converted.notna().sum()
                if valid_before == 0 or valid_after / max(valid_before, 1) >= 0.9:
                    df[col] = converted

        frames.append((log["metadata"], df))

    return frames

# ---------------------------------------------------------------------------
# Group → merged Parquet
# ---------------------------------------------------------------------------
def process_group(group: dict, output_dir: Path, verbose: bool = True) -> dict | None:
    well = group["well"]
    section = group["section"]
    xml_files = group["xml_files"]

    safe_section = section.replace(".", "_")
    out_name = f"{well}_{safe_section}in.parquet"
    out_path = output_dir / out_name

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Well: {well}  |  Section: {section}\"")
        print(f"  Files: {len(xml_files)}")
        print(f"  Output: {out_path}")
        print(f"{'='*60}")

    all_frames: list[pd.DataFrame] = []
    index_curve = None
    index_type = None
    columns_seen: dict[str, str] = {}

    for i, xml_path in enumerate(xml_files, 1):
        if verbose:
            print(f"  [{i:3d}/{len(xml_files)}] {xml_path.name}", end="\r", flush=True)
        try:
            parsed = parse_witsml_logs(xml_path)
        except Exception as exc:
            warnings.warn(f"Skipping {xml_path.name}: {exc}")
            continue

        for log in parsed:
            if not log["data"]:
                continue
            if index_curve is None:
                index_curve = log["metadata"].get("indexCurve", "")
                index_type = log["metadata"].get("indexType", "")
            for mnem, unit in zip(log["columns"], log["units"]):
                if mnem not in columns_seen:
                    columns_seen[mnem] = unit

        try:
            file_frames = _xml_to_df(xml_path)
        except Exception as exc:
            warnings.warn(f"Error converting {xml_path.name}: {exc}")
            continue

        for _meta, df in file_frames:
            df["_source_file"] = xml_path.name
            all_frames.append(df)

    if verbose:
        print()

    if not all_frames:
        warnings.warn(f"No data extracted for {well} {section}\". Skipping.")
        return None

    merged = pd.concat(all_frames, ignore_index=True, sort=False)

    if index_curve and index_curve in merged.columns:
        merged = merged.sort_values(index_curve).drop_duplicates(
            subset=[index_curve, "_source_file"], keep="last"
        )
    merged = merged.reset_index(drop=True)

    merged["_well"] = well
    merged["_section_in"] = float(section) if section != "unknown" else float("nan")

    meta_cols = ["_well", "_section_in", "_source_file"]
    data_cols = [c for c in merged.columns if c not in meta_cols]
    merged = merged[meta_cols + data_cols]

    merged.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)

    size_mb = out_path.stat().st_size / 1_048_576
    if verbose:
        print(f"  Rows: {len(merged):,}  |  Columns: {len(merged.columns)}  |  Size: {size_mb:.1f} MB")

    # catalog entry
    entry: dict = {
        "key": f"{well}_{section}in",
        "well": well,
        "section_in": float(section) if section != "unknown" else None,
        "parquet_file": str(out_path.relative_to(output_dir.parent)),
        "rows": len(merged),
        "columns": {mnem: unit for mnem, unit in columns_seen.items()},
        "size_mb": round(size_mb, 2),
        "source_files": len(xml_files),
    }

    if index_curve and index_curve in merged.columns:
        col = merged[index_curve].dropna()
        if not col.empty:
            entry["index_curve"] = index_curve
            entry["index_type"] = index_type or ""
            if pd.api.types.is_datetime64_any_dtype(col):
                entry["index_min"] = str(col.min())
                entry["index_max"] = str(col.max())
            else:
                entry["index_min"] = float(col.min())
                entry["index_max"] = float(col.max())

    return entry


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Convert WITSML folders to per-section Parquet files"
    )
    parser.add_argument(
        "assets_dir", nargs="?", type=Path, default=Path("Assets"),
        help="Root folder containing well/section subfolders (default: Assets/)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("data"),
        help="Output folder for .parquet files and catalog.json (default: data/)"
    )
    parser.add_argument(
        "--only", metavar="WELL_SECTION", nargs="+",
        help="Only process these groups, e.g. --only F-10_8.5 F-15_17.5"
    )
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()

    if not args.assets_dir.exists():
        print(f"[ERROR] Assets dir not found: {args.assets_dir}")
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    verbose = not args.quiet

    groups = discover_groups(args.assets_dir)
    if not groups:
        print("[ERROR] No WITSML groups discovered.")
        sys.exit(1)

    if verbose:
        print(f"\nDiscovered {len(groups)} group(s):")
        for g in groups:
            print(f"  {g['well']:8s}  {g['section']:6s}\"  ->  {len(g['xml_files'])} XML file(s)")

    # Optional filter
    if args.only:
        only_keys = {k.upper() for k in args.only}
        groups = [
            g for g in groups
            if f"{g['well']}_{g['section']}".upper() in only_keys
        ]
        if not groups:
            print("[ERROR] --only filter matched no groups.")
            sys.exit(1)

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assets_dir": str(args.assets_dir),
        "sections": [],
    }

    for group in groups:
        entry = process_group(group, args.output, verbose=verbose)
        if entry:
            catalog["sections"].append(entry)

    # catalog json
    catalog_path = args.output / "catalog.json"
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\nCatalog written: {catalog_path}")
        print(f"Done. {len(catalog['sections'])} section(s) exported.\n")


if __name__ == "__main__":
    main()
