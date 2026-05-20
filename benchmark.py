"""
benchmark.py - Lógica de benchmarking para comparar abordagens de download.

Mede o tempo de execução de cada abordagem, executa múltiplas repetições
e salva os resultados em CSV.
"""

import os
import csv
import time
import shutil
import statistics
from dataclasses import dataclass, field


@dataclass
class BenchmarkResult:
    """Resultado de um benchmark."""
    method: str
    num_pokemon: int
    num_workers: int
    repetitions: int
    times: list[float] = field(default_factory=list)

    @property
    def avg_time(self) -> float:
        return statistics.mean(self.times) if self.times else 0.0

    @property
    def std_time(self) -> float:
        return statistics.stdev(self.times) if len(self.times) > 1 else 0.0

    @property
    def min_time(self) -> float:
        return min(self.times) if self.times else 0.0

    @property
    def max_time(self) -> float:
        return max(self.times) if self.times else 0.0


def clean_images(output_dir: str):
    """Remove o diretório de imagens para garantir download limpo."""
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)


def run_benchmark(
    func,
    urls: list[str],
    output_dir: str,
    method_name: str,
    num_workers: int = 0,
    repetitions: int = 5,
    initial_times: list[float] = None,
) -> BenchmarkResult:
    """
    Executa o benchmark de uma função de download.

    Args:
        func: Função de download a ser benchmarked.
        urls: Lista de URLs dos pokémon.
        output_dir: Diretório de saída para as imagens.
        method_name: Nome do método (para registro).
        num_workers: Número de workers (0 para sequencial).
        repetitions: Número de repetições.

    Returns:
        BenchmarkResult com os tempos de execução.
    """
    result = BenchmarkResult(
        method=method_name,
        num_pokemon=len(urls),
        num_workers=num_workers,
        repetitions=repetitions,
    )
    
    if initial_times:
        result.times.extend(initial_times)

    runs_to_do = repetitions - len(result.times)

    for i in range(runs_to_do):
        # Limpa imagens antes de cada execução
        clean_images(output_dir)

        start = time.perf_counter()

        if num_workers > 0:
            func(urls, output_dir, num_workers)
        else:
            func(urls, output_dir)

        elapsed = time.perf_counter() - start
        result.times.append(elapsed)
        
        current_rep = len(result.times)

        print(
            f"  [{method_name}] Pokemon={len(urls)} Workers={num_workers} "
            f"Rep={current_rep}/{repetitions} Tempo={elapsed:.2f}s"
        )

    return result


def save_results_csv(results: list[BenchmarkResult], filename: str):
    """
    Salva os resultados do benchmark em um arquivo CSV.

    Args:
        results: Lista de BenchmarkResult.
        filename: Caminho do arquivo CSV de saída.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Método", "Num_Pokemon", "Num_Workers", "Repetições",
            "Tempo_Médio(s)", "Desvio_Padrão(s)", "Tempo_Min(s)", "Tempo_Max(s)", "Tempos_Brutos(s)"
        ])

        for r in results:
            tempos_brutos = ",".join(f"{t:.4f}" for t in r.times)
            writer.writerow([
                r.method,
                r.num_pokemon,
                r.num_workers,
                r.repetitions,
                f"{r.avg_time:.4f}",
                f"{r.std_time:.4f}",
                f"{r.min_time:.4f}",
                f"{r.max_time:.4f}",
                tempos_brutos
            ])

    print(f"\nResultados salvos em: {filename}")
