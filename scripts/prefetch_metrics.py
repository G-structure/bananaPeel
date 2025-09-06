from __future__ import annotations

from banana_peel.metrics import init_metrics


def main():
    lp, face = init_metrics()
    print("LPIPS and InsightFace initialized (models cached).")


if __name__ == "__main__":
    main()

