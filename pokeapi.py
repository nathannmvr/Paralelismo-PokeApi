"""
pokeapi.py - Funções de download de imagens de Pokémon da PokéAPI.

Implementa 4 abordagens:
  1. Sequencial
  2. Paralela com multiprocessing
  3. Paralela com threading
  4. Paralela com concurrent.futures
"""

import os
import requests
import multiprocessing
import threading
import concurrent.futures

API_BASE_URL = "https://pokeapi.co/api/v2/pokemon"


def get_pokemon_urls(limit: int) -> list[str]:
    """
    Obtém as URLs individuais dos pokémon a partir do endpoint da PokéAPI.

    Args:
        limit: Número de pokémon a buscar.

    Returns:
        Lista de URLs individuais (ex: https://pokeapi.co/api/v2/pokemon/1/).
    """
    urls = []
    offset = 0
    batch_size = min(limit, 1000)  # A API suporta até ~1300

    while len(urls) < limit:
        remaining = limit - len(urls)
        current_batch = min(batch_size, remaining)
        response = requests.get(
            API_BASE_URL,
            params={"limit": current_batch, "offset": offset}
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results", [])
        for pokemon in results:
            urls.append(pokemon["url"])
        offset += current_batch
        if not results:
            break

    return urls[:limit]


def download_pokemon_image(args: tuple) -> str | None:
    """
    Baixa a imagem front_default de um pokémon a partir da sua URL individual.

    Args:
        args: Tupla (url, output_dir) para compatibilidade com multiprocessing.

    Returns:
        Caminho do arquivo salvo ou None se não houver imagem.
    """
    url, output_dir = args
    try:
        # Busca dados do pokémon
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()

        pokemon_name = data["name"]
        image_url = data["sprites"]["front_default"]

        if not image_url:
            return None

        # Baixa a imagem
        img_response = requests.get(image_url, timeout=30)
        img_response.raise_for_status()

        # Salva no disco usando os
        filepath = os.path.join(output_dir, f"{pokemon_name}.png")
        with open(filepath, "wb") as f:
            f.write(img_response.content)

        return filepath

    except Exception as e:
        print(f"Erro ao baixar {url}: {e}")
        return None


# ============================================================
# Abordagem 1: Sequencial
# ============================================================

def sequential_download(urls: list[str], output_dir: str) -> list[str | None]:
    """
    Baixa imagens de pokémon de forma sequencial.

    Args:
        urls: Lista de URLs dos pokémon.
        output_dir: Diretório de saída para as imagens.

    Returns:
        Lista de caminhos dos arquivos salvos.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []
    for url in urls:
        result = download_pokemon_image((url, output_dir))
        results.append(result)
    return results


# ============================================================
# Abordagem 2: multiprocessing.Pool
# ============================================================

def parallel_multiprocessing(urls: list[str], output_dir: str, num_workers: int) -> list[str | None]:
    """
    Baixa imagens de pokémon usando multiprocessing.Pool.

    Args:
        urls: Lista de URLs dos pokémon.
        output_dir: Diretório de saída para as imagens.
        num_workers: Número de processos paralelos.

    Returns:
        Lista de caminhos dos arquivos salvos.
    """
    os.makedirs(output_dir, exist_ok=True)
    args = [(url, output_dir) for url in urls]

    with multiprocessing.Pool(processes=num_workers) as pool:
        results = pool.map(download_pokemon_image, args)

    return results


# ============================================================
# Abordagem 3: threading.Thread (divisão manual)
# ============================================================

def _thread_worker(urls_chunk: list[str], output_dir: str, results: list, start_index: int):
    """Worker para cada thread: baixa uma fatia das URLs."""
    for i, url in enumerate(urls_chunk):
        result = download_pokemon_image((url, output_dir))
        results[start_index + i] = result


def parallel_threading(urls: list[str], output_dir: str, num_workers: int) -> list[str | None]:
    """
    Baixa imagens de pokémon usando threading.Thread com divisão manual.

    Args:
        urls: Lista de URLs dos pokémon.
        output_dir: Diretório de saída para as imagens.
        num_workers: Número de threads.

    Returns:
        Lista de caminhos dos arquivos salvos.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = [None] * len(urls)
    threads = []

    # Divide as URLs entre as threads
    chunk_size = len(urls) // num_workers
    remainder = len(urls) % num_workers

    start = 0
    for i in range(num_workers):
        # Distribui o resto uniformemente
        end = start + chunk_size + (1 if i < remainder else 0)
        chunk = urls[start:end]

        t = threading.Thread(
            target=_thread_worker,
            args=(chunk, output_dir, results, start)
        )
        threads.append(t)
        t.start()
        start = end

    for t in threads:
        t.join()

    return results


# ============================================================
# Abordagem 4: concurrent.futures.ThreadPoolExecutor
# ============================================================

def parallel_concurrent_futures(urls: list[str], output_dir: str, num_workers: int) -> list[str | None]:
    """
    Baixa imagens de pokémon usando concurrent.futures.ThreadPoolExecutor.

    Args:
        urls: Lista de URLs dos pokémon.
        output_dir: Diretório de saída para as imagens.
        num_workers: Número de threads no pool.

    Returns:
        Lista de caminhos dos arquivos salvos.
    """
    os.makedirs(output_dir, exist_ok=True)
    args = [(url, output_dir) for url in urls]

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(download_pokemon_image, args))

    return results
