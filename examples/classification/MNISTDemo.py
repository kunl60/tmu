import logging
import argparse

import numpy as np

from tmu.data.mnist import MNIST
from tmu.models.classification.vanilla_classifier import TMClassifier
from tmu.tools import BenchmarkTimer
from tmu.util.cuda_profiler import CudaProfiler

_LOGGER = logging.getLogger(__name__)

def metrics(args):
    return dict(
        accuracy=[],
        train_time=[],
        test_time=[],
        args=vars(args)
    )

def main(args):
    experiment_results = metrics(args)
    data = MNIST().get()

    tm = TMClassifier(
        type_iii_feedback=False,
        number_of_clauses=args.num_clauses,
        T=args.T,
        s=args.s,
        max_included_literals=args.max_included_literals,
        platform=args.platform,
        weighted_clauses=args.weighted_clauses,
        seed=42,
        use_minimal_feedback=args.use_minimal_feedback,
        use_subsumption=args.use_subsumption,
        subsumption_theta=args.subsumption_theta,
        subsumption_eps0=args.subsumption_eps0,
        subsumption_beta=args.subsumption_beta,
        subsumption_stop_ratio=args.subsumption_stop_ratio,
        subsumption_stop_patience=args.subsumption_stop_patience
    )

    _LOGGER.info(f"Running {TMClassifier} for {args.epochs}")
    for epoch in range(args.epochs):
        benchmark_total = BenchmarkTimer(logger=None, text="Epoch Time")
        with benchmark_total:
            benchmark1 = BenchmarkTimer(logger=None, text="Training Time")
            with benchmark1:
                res = tm.fit(
                    data["x_train"].astype(np.uint32),
                    data["y_train"].astype(np.uint32),
                    metrics=["update_p"],
                )

            experiment_results["train_time"].append(benchmark1.elapsed())

            # print(res)
            benchmark2 = BenchmarkTimer(logger=None, text="Testing Time")
            with benchmark2:
                result = 100 * (tm.predict(data["x_test"]) == data["y_test"]).mean()
                experiment_results["accuracy"].append(result)
            experiment_results["test_time"].append(benchmark2.elapsed())

            _LOGGER.info(f"Epoch: {epoch + 1}, Accuracy: {result:.2f}, Training Time: {benchmark1.elapsed():.2f}s, "
                         f"Testing Time: {benchmark2.elapsed():.2f}s, "
                         f"Active clauses: {tm.number_of_active_clauses()}, "
                         f"Eaten this epoch: {tm.sub_eaten_last_epoch}, "
                         f"Subsumption on: {tm.subsumption_running}")

        if args.platform == "CUDA":
            CudaProfiler().print_timings(benchmark=benchmark_total)

    tm.save_clauses_txt("clauses_final.txt")


    return experiment_results


def default_args(**kwargs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clauses", default=100, type=int)
    parser.add_argument("--T", default=100, type=int)
    parser.add_argument("--s", default=10.0, type=float)
    parser.add_argument("--max_included_literals", default=32, type=int)
    parser.add_argument("--platform", default="CPU", type=str, choices=["CPU", "CPU_sparse", "CUDA"])
    parser.add_argument("--weighted_clauses", default=True, type=bool)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--use_minimal_feedback", default=False, type=bool)
    parser.add_argument("--use_subsumption", default=True, type=lambda v: v.lower() in ("1", "true", "yes"))
    parser.add_argument("--subsumption_theta", default=20, type=int)
    parser.add_argument("--subsumption_eps0", default=0.01, type=float)
    parser.add_argument("--subsumption_beta", default=0.2, type=float)
    parser.add_argument("--subsumption_stop_ratio", default=0.1, type=float)
    parser.add_argument("--subsumption_stop_patience", default=2, type=int)
    args = parser.parse_args()
    for key, value in kwargs.items():
        if key in args.__dict__:
            setattr(args, key, value)
    return args


if __name__ == "__main__":
    results = main(default_args())
    _LOGGER.info(results)
