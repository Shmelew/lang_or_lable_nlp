.PHONY: install test survey analyze annotation

install:
	pip install -e ".[dev]"

test:
	pytest -q

survey:            ## CPU: country distributions + question filter (needs data/raw/joint_evs_wvs.dta)
	python scripts/build_survey.py

# GPU steps run on Colab: notebooks/colab_run.ipynb

analyze:           ## CPU: all tables and figures from results/raw
	python scripts/analyze.py

annotation:        ## CPU: blind annotation sheet from the justifications
	python scripts/export_annotation.py
