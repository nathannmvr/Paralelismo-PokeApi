"""
main.py - Script principal do TP1: PokéAPI Parallel Download.

Executa benchmarks comparando abordagens sequencial e paralelas
para download de imagens de Pokémon, gera gráficos e exporta resultados.
"""

import os
import sys
import csv
import matplotlib
matplotlib.use("Agg")  # Backend não-interativo para gerar imagens
import matplotlib.pyplot as plt
import numpy as np

from pokeapi import (
    get_pokemon_urls,
    sequential_download,
    parallel_multiprocessing,
    parallel_threading,
    parallel_concurrent_futures,
)
from benchmark import run_benchmark, save_results_csv, clean_images, BenchmarkResult


# ============================================================
# Configurações do Benchmark
# ============================================================

POKEMON_COUNTS = [100, 500, 1000]
WORKER_CONFIGS = [2, 4, 8]
REPETITIONS = 5

IMAGES_DIR = os.path.join(os.path.dirname(__file__), "images")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def load_previous_times(filepath: str) -> dict:
    """Carrega os tempos brutos de execuções anteriores para continuar o benchmark."""
    recovered = {}
    if not os.path.exists(filepath):
        return recovered
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row["Método"]
            num_pokemon = int(row["Num_Pokemon"])
            workers = int(row["Num_Workers"])
            reps = int(row["Repetições"])
            
            times = []
            if "Tempos_Brutos(s)" in row and row["Tempos_Brutos(s)"]:
                times = [float(x) for x in row["Tempos_Brutos(s)"].split(",")]
            elif reps == 3:
                # Recupera os 3 tempos exatos a partir da média, min e max
                mean_val = float(row["Tempo_Médio(s)"])
                min_val = float(row["Tempo_Min(s)"])
                max_val = float(row["Tempo_Max(s)"])
                x1 = min_val
                x3 = max_val
                x2 = 3 * mean_val - x1 - x3
                times = [x1, x2, x3]
            elif reps == 1:
                times = [float(row["Tempo_Médio(s)"])]
            elif reps == 2:
                times = [float(row["Tempo_Min(s)"]), float(row["Tempo_Max(s)"])]
            
            if times:
                recovered[(method, num_pokemon, workers)] = times
    return recovered


def run_all_benchmarks(previous_times: dict = None) -> list[BenchmarkResult]:
    """Executa todos os benchmarks e retorna os resultados."""

    print("=" * 60)
    print("  TP1 - PokéAPI: Benchmark de Download Paralelo")
    print("=" * 60)

    # Busca URLs de pokémon (pega o máximo necessário)
    max_pokemon = max(POKEMON_COUNTS)
    print(f"\nBuscando URLs de {max_pokemon} pokémon...")
    all_urls = get_pokemon_urls(max_pokemon)
    print(f"  {len(all_urls)} URLs obtidas com sucesso.\n")

    all_results: list[BenchmarkResult] = []

    for count in POKEMON_COUNTS:
        urls = all_urls[:count]
        print(f"\n{'='*60}")
        print(f"  Testando com {count} pokémon")
        print(f"{'='*60}")

        # 1. Sequencial
        print(f"\n--- Sequencial ---")
        result = run_benchmark(
            func=sequential_download,
            urls=urls,
            output_dir=IMAGES_DIR,
            method_name="Sequencial",
            num_workers=0,
            repetitions=REPETITIONS,
            initial_times=previous_times.get(("Sequencial", count, 0)) if previous_times else None,
        )
        all_results.append(result)

        # 2-4. Abordagens paralelas com diferentes workers
        parallel_methods = [
            ("Multiprocessing", parallel_multiprocessing),
            ("Threading", parallel_threading),
            ("Concurrent.Futures", parallel_concurrent_futures),
        ]

        for method_name, func in parallel_methods:
            for workers in WORKER_CONFIGS:
                print(f"\n--- {method_name} (workers={workers}) ---")
                result = run_benchmark(
                    func=func,
                    urls=urls,
                    output_dir=IMAGES_DIR,
                    method_name=method_name,
                    num_workers=workers,
                    repetitions=REPETITIONS,
                    initial_times=previous_times.get((method_name, count, workers)) if previous_times else None,
                )
                all_results.append(result)

    return all_results


def generate_charts(results: list[BenchmarkResult]):
    """Gera gráficos comparativos dos resultados do benchmark."""

    os.makedirs(RESULTS_DIR, exist_ok=True)

    colors = {
        "Sequencial": "#E74C3C",
        "Multiprocessing": "#3498DB",
        "Threading": "#2ECC71",
        "Concurrent.Futures": "#F39C12",
    }

    # ============================================================
    # Gráfico 1: Barras agrupadas por quantidade de pokémon
    # ============================================================
    for count in POKEMON_COUNTS:
        fig, ax = plt.subplots(figsize=(12, 6))

        # Filtra resultados para este count
        count_results = [r for r in results if r.num_pokemon == count]

        labels = []
        avg_times = []
        std_times = []
        bar_colors = []

        for r in count_results:
            if r.num_workers == 0:
                label = r.method
            else:
                label = f"{r.method}\n({r.num_workers}w)"
            labels.append(label)
            avg_times.append(r.avg_time)
            std_times.append(r.std_time)
            bar_colors.append(colors.get(r.method, "#95A5A6"))

        x = np.arange(len(labels))
        bars = ax.bar(x, avg_times, yerr=std_times, capsize=4,
                      color=bar_colors, edgecolor="white", linewidth=0.5, alpha=0.9)

        # Adiciona valores nas barras
        for bar, avg in zip(bars, avg_times):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{avg:.1f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_xlabel("Método (workers)", fontsize=12)
        ax.set_ylabel("Tempo Médio (s)", fontsize=12)
        ax.set_title(f"Comparação de Tempo - {count} Pokémon", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()
        filepath = os.path.join(RESULTS_DIR, f"chart_bar_{count}.png")
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfico salvo: {filepath}")

    # ============================================================
    # Gráfico 2: Linhas - Speedup por número de workers
    # ============================================================
    for count in POKEMON_COUNTS:
        fig, ax = plt.subplots(figsize=(10, 6))

        # Tempo sequencial como referência
        seq_results = [r for r in results if r.method == "Sequencial" and r.num_pokemon == count]
        if not seq_results:
            continue
        seq_time = seq_results[0].avg_time

        for method_name in ["Multiprocessing", "Threading", "Concurrent.Futures"]:
            method_results = [r for r in results if r.method == method_name and r.num_pokemon == count]
            method_results.sort(key=lambda r: r.num_workers)

            workers = [r.num_workers for r in method_results]
            speedups = [seq_time / r.avg_time if r.avg_time > 0 else 0 for r in method_results]

            ax.plot(workers, speedups, marker="o", linewidth=2, markersize=8,
                    label=method_name, color=colors[method_name])

        # Linha de speedup ideal
        ax.plot(WORKER_CONFIGS, WORKER_CONFIGS, "--", color="gray", alpha=0.5, label="Speedup Ideal")

        ax.set_xlabel("Número de Workers", fontsize=12)
        ax.set_ylabel("Speedup (Tseq / Tpar)", fontsize=12)
        ax.set_title(f"Speedup vs. Workers - {count} Pokémon", fontsize=14, fontweight="bold")
        ax.set_xticks(WORKER_CONFIGS)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()
        filepath = os.path.join(RESULTS_DIR, f"chart_speedup_{count}.png")
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfico salvo: {filepath}")

    # ============================================================
    # Gráfico 3: Comparação geral (todos os counts)
    # ============================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)

    for idx, count in enumerate(POKEMON_COUNTS):
        ax = axes[idx]
        count_results = [r for r in results if r.num_pokemon == count]

        labels = []
        avg_times = []
        bar_colors = []

        for r in count_results:
            if r.num_workers == 0:
                label = r.method
            else:
                label = f"{r.method}\n({r.num_workers}w)"
            labels.append(label)
            avg_times.append(r.avg_time)
            bar_colors.append(colors.get(r.method, "#95A5A6"))

        x = np.arange(len(labels))
        ax.barh(x, avg_times, color=bar_colors, edgecolor="white", linewidth=0.5, alpha=0.9)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Tempo Médio (s)", fontsize=10)
        ax.set_title(f"{count} Pokémon", fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)

    plt.suptitle("Comparação Geral de Tempo de Download", fontsize=14, fontweight="bold")
    plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, "chart_comparison.png")
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {filepath}")


def load_results_from_csv(filepath: str) -> list[BenchmarkResult]:
    """Carrega resultados de um CSV previamente salvo (para re-gerar gráficos)."""
    results = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = BenchmarkResult(
                method=row["Método"],
                num_pokemon=int(row["Num_Pokemon"]),
                num_workers=int(row["Num_Workers"]),
                repetitions=int(row["Repetições"]),
                times=[float(row["Tempo_Médio(s)"])],  # Apenas média disponível
            )
            results.append(r)
    return results


def main():
    """Ponto de entrada principal."""

    # Verifica se deve apenas gerar gráficos a partir de CSV existente
    if len(sys.argv) > 1 and sys.argv[1] == "--charts-only":
        csv_path = os.path.join(RESULTS_DIR, "benchmark_results.csv")
        if os.path.exists(csv_path):
            print("Gerando gráficos a partir dos resultados existentes...")
            results = load_results_from_csv(csv_path)
            generate_charts(results)
            return
        else:
            print(f"Arquivo CSV não encontrado: {csv_path}")
            sys.exit(1)

    # Executa benchmarks completos
    csv_path = os.path.join(RESULTS_DIR, "benchmark_results.csv")
    previous_times = load_previous_times(csv_path)
    results = run_all_benchmarks(previous_times)

    # Salva resultados em CSV
    save_results_csv(results, csv_path)

    # Gera gráficos
    print("\nGerando gráficos...")
    generate_charts(results)

    # Limpa imagens temporárias
    clean_images(IMAGES_DIR)

    print("\n" + "=" * 60)
    print("  Benchmark finalizado com sucesso!")
    print(f"  Resultados: {csv_path}")
    print(f"  Gráficos: {RESULTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
