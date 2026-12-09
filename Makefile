PYTHON ?= python3
AGGREGATES = results/aggregates

.PHONY: test figures maps tables clean

test:
	$(PYTHON) -m pytest -q

figures:
	$(PYTHON) analysis/adaptation_figures.py --extension $(AGGREGATES) --figures output/figures

# Cortical-map figures (Fig. 4 and two supplementary figures); needs nilearn.
maps:
	$(PYTHON) analysis/maps_figures.py --extension $(AGGREGATES) --figures output/figures

tables:
	$(PYTHON) analysis/adaptation_tables.py --extension $(AGGREGATES) --tables output/tables

clean:
	rm -rf output
