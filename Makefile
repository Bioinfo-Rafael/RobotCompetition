.PHONY: diagnostics-test diagnostics-demo diagnostics-analyze diagnostics-report diagnostics-compare evaluation-build diagnostics-renderer-smoke diagnostics-local-smoke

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

evaluation-build:
	docker build -f Dockerfile.evaluation -t parc2026-evaluation .

diagnostics-renderer-smoke: evaluation-build
	docker run --rm parc2026-evaluation scripts/run_local_diagnostics.sh renderer-smoke

diagnostics-local-smoke:
	scripts/run_container_diagnostics.sh
