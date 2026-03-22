#!/usr/bin/env python3
"""Daily pipeline: fetch data, train LogisticRegression, output FULL/MIN decision."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_loader import load_series
from features import build_training_frame, latest_feature_row, merge_brent_wti

ROOT = Path(__file__).resolve().parent


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_previous_output(output_dir: Path) -> dict | None:
    p = output_dir / "today.json"
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def decide_action(prob_up: float, thr_hi: float, thr_lo: float) -> str:
    if prob_up > thr_hi:
        return "FULL"
    if prob_up < thr_lo:
        return "MIN"
    return "MIN"


def macos_notify(title: str, message: str) -> None:
    script = f'display notification "{message}" with title "{title}"'
    try:
        subprocess.run(
            ["osascript", "-e", script],
            check=False,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def main() -> int:
    cfg = load_config()
    data_dir = ROOT / cfg["data_dir"]
    output_dir = ROOT / cfg["output_dir"]
    model_dir = ROOT / cfg["model_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    brent_csv = data_dir / "brent.csv"
    wti_csv = data_dir / "wti.csv"
    syms = cfg["symbols"]

    brent, wti = load_series(
        brent_csv,
        wti_csv,
        period=cfg.get("download_period", "1y"),
        interval=cfg.get("interval", "1d"),
        retries=int(cfg.get("fetch_retries", 3)),
        sleep_s=float(cfg.get("retry_sleep_seconds", 2)),
        brent_symbol=syms["brent"],
        wti_symbol=syms["wti"],
    )

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prev = read_previous_output(output_dir)

    if brent.empty:
        out = {
            "date": today_str,
            "brent_price": None,
            "signal": "UNKNOWN",
            "confidence": None,
            "action": (prev or {}).get("action", "MIN"),
            "note": "no_brent_data_used_previous_or_min",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "today.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    merged = merge_brent_wti(brent, wti)
    brent_price = float(merged["brent_close"].iloc[-1])

    X, y = build_training_frame(merged)
    X_latest, vol_cv = latest_feature_row(merged)

    action = "MIN"
    signal = "DOWN"
    confidence: float | None = None
    note: str | None = None

    min_samples = 40
    if X.empty or len(X) < min_samples or X_latest.empty:
        action = (prev or {}).get("action", "MIN")
        note = "insufficient_history_used_previous_or_min"
    else:
        try:
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(X, y)
            proba = model.predict_proba(X_latest)[0]
            # class order: clf.classes_
            clf = model.named_steps["clf"]
            pos_idx = int(np.where(clf.classes_ == 1)[0][0])
            confidence = float(proba[pos_idx])
            signal = "UP" if confidence >= 0.5 else "DOWN"
            action = decide_action(
                confidence,
                float(cfg.get("prob_full_threshold", 0.6)),
                float(cfg.get("prob_min_threshold", 0.4)),
            )
        except Exception as e:  # noqa: BLE001
            action = "MIN"
            signal = "DOWN"
            confidence = None
            note = f"model_error_default_min:{type(e).__name__}"

    vol_thr = float(cfg.get("volatility_cv_threshold", 0.05))
    if vol_cv == vol_cv and vol_cv > vol_thr:
        action = "FULL"
        note = (note + ";" if note else "") + "volatility_hedge_full"

    out = {
        "date": today_str,
        "brent_price": round(brent_price, 4),
        "signal": signal,
        "confidence": None if confidence is None else round(confidence, 4),
        "action": action,
    }
    if note:
        out["note"] = note

    with open(output_dir / "today.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(json.dumps(out, ensure_ascii=False, indent=2))

    if cfg.get("notify_macos"):
        macos_notify("油价策略", f"{out['action']} — Brent {out['brent_price']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
