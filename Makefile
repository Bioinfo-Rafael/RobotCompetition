.PHONY: diagnostics-test diagnostics-demo diagnostics-analyze diagnostics-report diagnostics-compare

DIAGNOSTICS_DEMO_DIR ?= /tmp/parc-diagnostics-demo

diagnostics-test:
	pytest -q tests/test_diagnostics.py

diagnostics-demo:
	@test ! -e "$(DIAGNOSTICS_DEMO_DIR)" || (echo "Refusing to overwrite $(DIAGNOSTICS_DEMO_DIR); choose DIAGNOSTICS_DEMO_DIR=/tmp/new-demo" && exit 1)
	python -m diagnostics.synthetic --output "$(DIAGNOSTICS_DEMO_DIR)"
	python -m diagnostics.all "$(DIAGNOSTICS_DEMO_DIR)"
	@echo "Open $(DIAGNOSTICS_DEMO_DIR)/analysis/report.html"

diagnostics-analyze:
	python -m diagnostics.analyze $(RUN)

diagnostics-report:
	python -m diagnostics.build_report $(RUN)

diagnostics-compare:
	python -m diagnostics.compare_runs $(RUNS)
