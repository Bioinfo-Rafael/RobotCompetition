.PHONY: diagnostics-test diagnostics-demo diagnostics-analyze diagnostics-report diagnostics-compare

diagnostics-test:
	pytest -q tests/test_diagnostics.py

diagnostics-demo:
	rm -rf /tmp/parc-diagnostics-demo
	python -m diagnostics.synthetic --output /tmp/parc-diagnostics-demo
	python -m diagnostics.all /tmp/parc-diagnostics-demo
	@echo "Open /tmp/parc-diagnostics-demo/analysis/report.html"

diagnostics-analyze:
	python -m diagnostics.analyze $(RUN)

diagnostics-report:
	python -m diagnostics.build_report $(RUN)

diagnostics-compare:
	python -m diagnostics.compare_runs $(RUNS)
