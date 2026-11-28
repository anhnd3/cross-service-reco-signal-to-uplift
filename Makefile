.PHONY: probe test backup info

info:
	uv run csr info

# Probe 14 ngày T-ECD Small: điền D0/D13 (xem configs/datasets/tecd_small.yaml)
probe:
	uv run python third_party/tecd/tecd_downloader.py -p dataset/small \
	  -m retail marketplace offers reviews -b $(D0) -e $(D13) -d data/raw/tecd -w 4

test:
	uv run pytest -q

backup:
	scripts/wsl/backup_to_d.sh
