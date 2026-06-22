.PHONY: train bench plot lint

train:           ## local multi-GPU training (GPUS=2 STRATEGY=fsdp)
	./scripts/run_local_train.sh

bench:           ## local vLLM benchmark sweep (MODEL=... TP=2)
	./scripts/run_local_bench.sh

plot:            ## regenerate plots from an existing CSV
	python serving/plot_results.py --csv results/sweep_tp1.csv --out-dir results/

lint:            ## syntax-check all python
	python -m py_compile training/*.py serving/*.py
