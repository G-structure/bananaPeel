PY ?= uv run python

.PHONY: venv sanity cloak eval ui freeze

venv:
	uv venv .venv
	uv lock
	uv sync
	@echo "To install CUDA wheels: uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"

sanity:
	$(PY) scripts/quick_sanity.py

sanity-pixart:
	$(PY) scripts/pixart_sanity.py

cloak:
	@[ -n "$(IMG)" ] || (echo "Usage: make cloak IMG=assets/images/alice.png" && exit 1)
	$(PY) -m banana_peel.cloaker --in $(IMG) --out artifacts/$(notdir $(IMG:.png=_cloaked.png)) --mode dct --profile robust --eps 0.0235

eval:
	$(PY) -m banana_peel.eval_harness_gemini --images assets/images --out artifacts --prompts assets/prompts.json

ui:
	$(PY) -m banana_peel.ui

freeze:
	uv pip freeze > requirements.txt

test:
	uv run pytest -q

metrics:
	@[ -n "$(IMG)" ] || (echo "Usage: make metrics IMG=assets/images/alice.png" && exit 1)
	$(PY) scripts/metrics_sanity.py --img $(IMG)

prefetch-metrics:
	$(PY) scripts/prefetch_metrics.py

fetch-faces:
	bash scripts/fetch_synthetic_faces.sh 5
	$(PY) scripts/gen_masks.py --images assets/images --out assets/masks
